#!/usr/bin/env python3
"""
inverse_node.py - 1D 中子输运反问题：反演裂变截面（无归一化版本）
=================================================================

已知条件：
  - 参考通量 φ_ref(x) 来自 OpenMC/Deterministic 计算（包含绝对值）
  - 第2/3材料的完整宏观截面：σ_t[1:3], σ_s[1:3], νσ_f[1:3]
  - 第1材料的总截面和散射截面：σ_t[0], σ_s[0]
  - 本征值 k_eff（来自参考解）
  - 有限数量的通量测量点（用户指定）

待求参数：
  - 第1材料的裂变截面 νσ_f[0]
  - PINN网络权重

训练结构：单一训练循环（无外层k_eff迭代）
关键修改：移除通量归一化，保留绝对尺度信息
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from numpy.polynomial.legendre import leggauss

from net1d_node import HardInterfaceNet1D, SoftInterfaceNet1D

# 全局设备变量
device = None

# ============================================================================
# 可学习参数类
# ============================================================================

class LearnableSigmaF(nn.Module):
    """
    可学习的裂变截面参数
    使用softplus确保参数始终为正
    """
    def __init__(self, init_value=0.8, device=None):
        super().__init__()
        # 初始化：将值转换为log域以便优化
        # softplus(x) = log(1 + exp(x))，逆运算：x = log(exp(v) - 1)
        init_raw = np.log(np.exp(init_value) - 1.0 + 1e-8)
        self.raw_value = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32, device=device))
        
    @property
    def sigma_f(self):
        """返回实际的裂变截面值（始终为正）"""
        return F.softplus(self.raw_value)
    
    def forward(self):
        return self.sigma_f

# ============================================================================
# 分布式辅助函数
# ============================================================================

GPU_MEM = {0: 22, 1: 22, 2: 22, 3: 22}

def setup_distributed(port=29500):
    """初始化分布式环境（强制使用 127.0.0.1 避免 10049）"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
    else:
        return 0, 0, 1
    
    if world_size > 1:
        # 强制使用 127.0.0.1 作为主节点地址
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(port))
        
        backend = 'gloo' if os.name == 'nt' else 'nccl'
        init_method = f'tcp://127.0.0.1:{port}'
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            init_method=init_method,
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    else:
        return 0, 0, 1

def get_local_chunk_size(total_size, rank, world_size):
    """根据 GPU 显存大小分配采样点数量"""
    if world_size == 1:
        return total_size
    ratios = [GPU_MEM.get(i, 1) for i in range(world_size)]
    total = sum(ratios)
    base = int(total_size * ratios[rank] / total)
    if rank == world_size - 1:
        base += total_size - sum(int(total_size * ratios[i] / total) for i in range(world_size))
    return max(base, 1)

def reduce_mean(tensor, world_size):
    """跨进程平均"""
    if world_size > 1:
        value = tensor.detach().clone()
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value = value / world_size
    return value

def cleanup_ddp():
    """清理分布式环境"""
    if dist.is_initialized():
        dist.destroy_process_group()

def leggauss_torch(order, dev):
    """Legendre-Gauss求积点"""
    mu, w = leggauss(order)
    return (torch.tensor(mu, dtype=torch.float32, device=dev),
            torch.tensor(w, dtype=torch.float32, device=dev))

def find_free_port():
    """查找空闲端口"""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port

# ============================================================================
# 反问题训练器
# ============================================================================

class InverseTrainer(nn.Module):
    """
    1D 中子输运反问题训练器
    
    反演目标：
      - 第1材料的裂变截面 νσ_f[0]
      - PINN网络权重
    """
    
    def __init__(self, args, rank=0, local_rank=0, world_size=1):
        super().__init__()
        self.args = args
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        
        # 几何和材料参数
        self.x_end = args.x_end
        self.interfaces = sorted(args.interfaces)
        self.n_regions = len(self.interfaces) + 1
        self.n_nodes = self.n_regions + 1
        self.is_hard = (args.bc_mode == 'all_hard_buffer')
        
        # 已知截面参数
        self.sigma_t = torch.tensor(args.sigma_t, dtype=torch.float32, device=device)
        self.sigma_s = torch.tensor(args.sigma_s, dtype=torch.float32, device=device)
        self.nu_sigma_f_known = torch.tensor(args.nu_sigma_f, dtype=torch.float32, device=device)
        self.sigma_a = self.sigma_t - self.sigma_s
        
        # 求积点和权重
        self.mu_phi, self.w_phi = leggauss_torch(args.quad_order_phi, device)
        self.n_phi = len(self.mu_phi)
        self.mu_eval, self.w_eval = leggauss_torch(args.quad_order_eval, device)
        self.n_eval = len(self.mu_eval)
        
        # 可学习的裂变截面（只用于第1材料）
        self.learnable_sigma_f = LearnableSigmaF(
            init_value=args.nu_sigma_f_init,
            device=device
        )
        
        # 已知的本征值（反问题中作为固定参数）
        self.k_eff = torch.tensor(args.known_keff, dtype=torch.float32, device=device)
        self.k_eff.requires_grad = False
        
        # 初始化PINN网络
        torch.manual_seed(args.seed)
        if self.is_hard:
            self.model = HardInterfaceNet1D(
                x_end=args.x_end,
                interfaces=args.interfaces,
                bc_left=args.bc_left,
                bc_right=args.bc_right,
                sigma_t=args.sigma_t,
                sigma_s=args.sigma_s,
                nu_sigma_f=args.nu_sigma_f,
                mu_phi=self.mu_phi.cpu().numpy(),
                w_phi=self.w_phi.cpu().numpy(),
                bc_mode='all_hard_buffer',
                delta=args.delta,
                fourier_dim=args.fourier_dim,
                n_hidden=args.n_hidden,
                n_layers=args.n_layers,
                use_checkpoint=args.use_checkpoint
            ).to(device)
        else:
            self.model = SoftInterfaceNet1D(
                x_end=args.x_end,
                interfaces=args.interfaces,
                n_regions=self.n_regions,
                fourier_dim=args.fourier_dim,
                n_hidden=args.n_hidden,
                n_layers=args.n_layers,
                use_checkpoint=args.use_checkpoint
            ).to(device)
        
        # 优化器（网络参数 + 可学习裂变截面）
        self.optimizer = torch.optim.Adam(
            list(self.model.parameters()) + list(self.learnable_sigma_f.parameters()),
            lr=args.lr_start
        )
        self.grad_clip = args.grad_clip
        
        # 参考数据（需要加载）
        self.ref_data = None
        if args.flux_ref_path and os.path.exists(args.flux_ref_path):
            self.ref_data = dict(np.load(args.flux_ref_path))
            
            # 准备测量点数据
            self.x_flux_ref = torch.tensor(self.ref_data['x'], dtype=torch.float32, device=device)
            self.phi_flux_ref = torch.tensor(self.ref_data['scalar_flux'], dtype=torch.float32, device=device)
            
            # ★ 修改：不归一化参考通量（保留绝对值）
            # self.phi_flux_ref = self.phi_flux_ref / self.phi_flux_ref.mean()  # 删除这一行
            
            # 采样指定数量的测量点
            self.x_flux_measured, self.phi_flux_measured = self._sample_flux_measurements()
            
            if self.rank == 0:
                print(f"[INFO] Loaded reference flux from {args.flux_ref_path}")
                print(f"[INFO] Reference k_eff = {self.ref_data.get('keff', 'N/A')}")
                print(f"[INFO] Total reference points: {len(self.x_flux_ref)}")
                print(f"[INFO] Reference flux range: [{self.phi_flux_ref.min().item():.3e}, {self.phi_flux_ref.max().item():.3e}]")
                print(f"[INFO] Measurement points: {len(self.x_flux_measured)} (mode: {args.flux_sample_mode})")
                print(f"[INFO] NOTE: Using absolute flux values (no normalization)")
        
        # 随机种子（不同进程用不同种子）
        torch.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)
    
    def _sample_flux_measurements(self):
        """
        从参考通量中采样指定数量的测量点
        """
        n_total = len(self.x_flux_ref)
        n_measure = min(self.args.n_flux_measurements, n_total)
        
        if n_measure >= n_total:
            return self.x_flux_ref, self.phi_flux_ref
        
        mode = self.args.flux_sample_mode
        
        if mode == 'uniform':
            indices = np.linspace(0, n_total - 1, n_measure, dtype=int)
            x_measured = self.x_flux_ref[indices]
            phi_measured = self.phi_flux_ref[indices]
        
        elif mode == 'random':
            np.random.seed(self.args.seed)
            indices = np.random.choice(n_total, n_measure, replace=False)
            x_measured = self.x_flux_ref[indices]
            phi_measured = self.phi_flux_ref[indices]
        
        elif mode == 'interface':
            n_per_region = n_measure // (self.n_regions + 1)
            indices = []
            
            uniform_indices = np.linspace(0, n_total - 1, n_measure // 2, dtype=int)
            indices.extend(uniform_indices)
            
            for xi in self.interfaces:
                dist_to_interface = np.abs(self.x_flux_ref.cpu().numpy() - xi)
                interface_indices = np.argpartition(dist_to_interface, n_per_region)[:n_per_region]
                indices.extend(interface_indices)
            
            for x_bound in [0.0, self.x_end]:
                dist_to_bound = np.abs(self.x_flux_ref.cpu().numpy() - x_bound)
                bound_indices = np.argpartition(dist_to_bound, n_per_region)[:n_per_region]
                indices.extend(bound_indices)
            
            indices = np.unique(indices)
            
            if len(indices) < n_measure:
                remaining = n_measure - len(indices)
                available = np.setdiff1d(np.arange(n_total), indices)
                extra = np.random.choice(available, min(remaining, len(available)), replace=False)
                indices = np.concatenate([indices, extra])
            
            indices = indices[:n_measure]
            x_measured = self.x_flux_ref[indices]
            phi_measured = self.phi_flux_ref[indices]
        
        elif mode == 'adaptive':
            np.random.seed(self.args.seed)
            
            phi_np = self.phi_flux_ref.cpu().numpy()
            gradient = np.abs(np.gradient(phi_np))
            
            weights = gradient + 1e-8
            weights = weights / weights.sum()
            
            indices = np.random.choice(n_total, n_measure, replace=False, p=weights)
            
            n_uniform = n_measure // 4
            uniform_indices = np.linspace(0, n_total - 1, n_uniform, dtype=int)
            indices = np.unique(np.concatenate([indices, uniform_indices]))[:n_measure]
            
            x_measured = self.x_flux_ref[indices]
            phi_measured = self.phi_flux_ref[indices]
        
        else:
            raise ValueError(f"Unknown flux_sample_mode: {mode}")
        
        sort_idx = torch.argsort(x_measured)
        x_measured = x_measured[sort_idx]
        phi_measured = phi_measured[sort_idx]
        
        return x_measured, phi_measured
    
    def get_nu_sigma_f(self):
        """返回完整的裂变截面张量"""
        nu_sigma_f = self.nu_sigma_f_known.clone()
        nu_sigma_f[0] = self.learnable_sigma_f.sigma_f
        return nu_sigma_f
    
    def region_idx(self, x):
        """计算位置x所属的区域索引"""
        idx = torch.zeros_like(x, dtype=torch.long, device=x.device)
        for i, xi in enumerate(self.interfaces):
            idx = torch.where(x > xi, torch.full_like(idx, i + 1, device=x.device), idx)
        return idx
    
    def sample_interior(self):
        """采样内部点"""
        n_total = self.args.n_interior
        n_local = get_local_chunk_size(n_total, self.rank, self.world_size)
        
        n_bc = int(n_local * self.args.boundary_sample_ratio)
        n_if = int(n_local * self.args.interface_sample_ratio)
        n_uni = max(n_local - n_bc - n_if, 1)
        
        x_uni = torch.rand(n_uni, device=device) * self.x_end
        
        strip = min(3.0 * self.args.delta, 0.3 * self.x_end)
        x_bc_list = []
        
        if self.args.bc_left == 'V':
            n_left = n_bc // 2 if self.args.bc_right == 'V' else n_bc
            x_bc_list.append(torch.rand(n_left, device=device) * strip)
        
        if self.args.bc_right == 'V':
            n_right = n_bc // 2 if self.args.bc_left == 'V' else n_bc
            x_bc_list.append(self.x_end - torch.rand(n_right, device=device) * strip)
        
        x_bc = torch.cat(x_bc_list) if x_bc_list else torch.empty(0, device=device)
        
        x_if = self._sample_interface_strip(n_if)
        
        x = torch.cat([x_uni, x_bc, x_if])
        perm = torch.randperm(x.shape[0], device=device)
        return x[perm]
    
    def _sample_interface_strip(self, n_if_total):
        """Strip模式采样界面附近的点"""
        if n_if_total <= 0 or len(self.interfaces) == 0:
            return torch.empty(0, device=device)
        
        strip = self.args.interface_strip_width
        if strip is None:
            strip = min(3.0 * self.args.delta, 0.3 * self.x_end)
        
        all_pts = [0.0] + self.interfaces + [self.x_end]
        min_width = min(np.diff(all_pts))
        strip = min(strip, 0.5 * min_width)
        
        x_if_list = []
        n_per = max(n_if_total // max(len(self.interfaces), 1), 1)
        
        for xi in self.interfaces:
            nh = n_per // 2
            x_if_list.append(xi - torch.rand(nh, device=device) * strip)
            x_if_list.append(xi + torch.rand(n_per - nh, device=device) * strip)
        
        return torch.cat(x_if_list) if x_if_list else torch.empty(0, device=device)
    
    def compute_pde_loss(self, x):
        """计算PDE残差损失"""
        N_pts = x.shape[0]
        
        n_total = self.n_phi
        mu_all = self.mu_phi.repeat(N_pts)
        x_all = x.repeat_interleave(n_total).requires_grad_(True)
        
        psi_all = self.model(x_all, mu_all)
        
        psi_mat = psi_all.reshape(N_pts, self.n_phi)
        phi = torch.sum(psi_mat * self.w_phi.unsqueeze(0), dim=1)
        
        grads = torch.autograd.grad(psi_all, x_all, 
                                    grad_outputs=torch.ones_like(psi_all), 
                                    create_graph=True)[0]
        stream = mu_all * grads
        
        absorption = torch.zeros_like(psi_all)
        source = torch.zeros_like(psi_all)
        rid_all = self.region_idx(x).repeat_interleave(n_total)
        
        nu_sigma_f = self.get_nu_sigma_f()
        
        for i in range(self.n_regions):
            mask = (rid_all == i)
            if not mask.any():
                continue
            
            absorption[mask] = self.sigma_t[i] * psi_all[mask]
            
            phi_mask = phi.repeat_interleave(self.n_phi)[mask]
            src_scatter = self.sigma_s[i] * phi_mask / 2.0
            src_fission = nu_sigma_f[i] * phi_mask / (2.0 * self.k_eff)
            source[mask] = src_scatter + src_fission
        
        residual = stream + absorption - source
        
        loss_pde = torch.tensor(0.0, device=device)
        for i in range(self.n_regions):
            mask = (rid_all == i)
            if mask.any():
                loss_pde = loss_pde + (residual[mask] ** 2).mean()
        
        return loss_pde, phi
    
    def compute_bc_loss(self):
        """边界条件损失"""
        if self.is_hard:
            return torch.tensor(0.0, device=device)
        
        bc_loss = torch.tensor(0.0, device=device)
        n_bc = self.args.n_bc_per_face
        
        if self.args.bc_left == 'V':
            x_s = torch.zeros(n_bc, device=device)
            mask = self.mu_phi > 0
            mu_in = self.mu_phi[mask]
            if len(mu_in) > 0:
                mu_flat = mu_in.unsqueeze(0).repeat(n_bc, 1).reshape(-1)
                x_rep = x_s.repeat_interleave(len(mu_in))
                psi = self.model(x_rep, mu_flat)
                bc_loss = bc_loss + (psi ** 2).mean()
        
        elif self.args.bc_left == 'R':
            x_s = torch.zeros(n_bc, device=device)
            mu_flat = self.mu_phi.unsqueeze(0).repeat(n_bc, 1).reshape(-1)
            x_rep = x_s.repeat_interleave(len(self.mu_phi))
            psi = self.model(x_rep, mu_flat)
            psi_mirror = self.model(x_rep, -mu_flat)
            bc_loss = bc_loss + ((psi - psi_mirror) ** 2).mean()
        
        if self.args.bc_right == 'V':
            x_s = torch.full((n_bc,), self.x_end, device=device)
            mask = self.mu_phi < 0
            mu_in = self.mu_phi[mask]
            if len(mu_in) > 0:
                mu_flat = mu_in.unsqueeze(0).repeat(n_bc, 1).reshape(-1)
                x_rep = x_s.repeat_interleave(len(mu_in))
                psi = self.model(x_rep, mu_flat)
                bc_loss = bc_loss + (psi ** 2).mean()
        
        elif self.args.bc_right == 'R':
            x_s = torch.full((n_bc,), self.x_end, device=device)
            mu_flat = self.mu_phi.unsqueeze(0).repeat(n_bc, 1).reshape(-1)
            x_rep = x_s.repeat_interleave(len(self.mu_phi))
            psi = self.model(x_rep, mu_flat)
            psi_mirror = self.model(x_rep, -mu_flat)
            bc_loss = bc_loss + ((psi - psi_mirror) ** 2).mean()
        
        return bc_loss
    
    def compute_interface_loss(self):
        """界面连续性损失"""
        if self.is_hard:
            return torch.tensor(0.0, device=device)
        
        loss_if = torch.tensor(0.0, device=device)
        n_sample = self.args.n_bc_per_face
        
        for k, xi in enumerate(self.interfaces, start=1):
            x_if = torch.full((n_sample,), xi, device=device, requires_grad=True)
            mu_angles = self.mu_phi
            n_ang = len(mu_angles)
            
            x_rep = x_if.repeat_interleave(n_ang)
            mu_rep = mu_angles.repeat(n_sample)
            
            psi_left = self.model(x_rep, mu_rep, head_idx=k - 1)
            psi_right = self.model(x_rep, mu_rep, head_idx=k)
            
            loss_psi = ((psi_left - psi_right) ** 2).mean()
            loss_if = loss_if + loss_psi
            
            phi_left = torch.sum(psi_left.reshape(n_sample, n_ang) * self.w_phi.unsqueeze(0), dim=1)
            phi_right = torch.sum(psi_right.reshape(n_sample, n_ang) * self.w_phi.unsqueeze(0), dim=1)
            loss_phi = ((phi_left - phi_right) ** 2).mean()
            loss_if = loss_if + 0.1 * loss_phi
        
        return loss_if
    
    def evaluate_scalar_flux(self, x):
        """计算标通量"""
        N_pts = x.shape[0]

        psi_rep = self.model(x.repeat_interleave(self.n_eval), self.mu_eval.repeat(N_pts))
        psi_mat = psi_rep.reshape(N_pts, self.n_eval)
        return torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)
    
    def compute_flux_fit_loss(self):
        """
        计算通量拟合损失（无归一化版本）
        
        直接比较绝对通量值，保留尺度信息
        """
        if self.ref_data is None:
            return torch.tensor(0.0, device=device), None
        
        # 使用预采样的测量点
        x_meas = self.x_flux_measured
        phi_ref_meas = self.phi_flux_measured  # 已经是原始值（未归一化）
        
        # 计算PINN预测通量（在测量点位置）
        phi_pinn_meas = self.evaluate_scalar_flux(x_meas)
        
        # ★ 修改：不归一化，直接比较绝对值
        loss_flux = torch.mean((phi_pinn_meas - phi_ref_meas) ** 2)
        
        return loss_flux, phi_pinn_meas
    
    def train(self):
        """训练循环"""
        
        if self.rank == 0:
            print(f"\n{'='*70}")
            print(f" INVERSE PROBLEM: Recover νσ_f[0] (No Normalization)")
            print(f"{'='*70}")
            print(f" Regions: {self.n_regions} | Interfaces: {self.interfaces}")
            print(f" BC: L={self.args.bc_left} | R={self.args.bc_right}")
            print(f" Known k_eff: {self.k_eff.item():.6f}")
            print(f" Initial νσ_f[0] guess: {self.learnable_sigma_f.sigma_f.item():.6f}")
            print(f" Flux measurement points: {self.args.n_flux_measurements}")
            print(f" Flux sample mode: {self.args.flux_sample_mode}")
            print(f" Training epochs: {self.args.n_epochs}")
            print(f" Learning rate schedule: {self.args.lr_start} → {self.args.lr_end}")
            print(f" Loss weights: pde={self.args.weight_pde}, "
                  f"bc={self.args.weight_bc}, if={self.args.weight_if}, "
                  f"flux={self.args.weight_flux}")
            print(f"{'='*70}\n")
        
        # 历史记录
        history = {
            'epoch': [],
            'loss': [],
            'loss_pde': [],
            'loss_bc': [],
            'loss_if': [],
            'loss_flux': [],
            'sigma_f': [],
            'sigma_f_error': []
        }
        
        for epoch in range(self.args.n_epochs):
            progress = epoch / self.args.n_epochs
            current_lr = self.args.lr_start + (self.args.lr_end - self.args.lr_start) * progress
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = current_lr
            
            self.optimizer.zero_grad()
            
            x = self.sample_interior()
            
            loss_pde, phi = self.compute_pde_loss(x)
            loss_bc = self.compute_bc_loss()
            loss_if = self.compute_interface_loss()
            loss_flux, phi_pinn = self.compute_flux_fit_loss()
            
            loss = (self.args.weight_pde * loss_pde +
                    self.args.weight_bc * loss_bc +
                    self.args.weight_if * loss_if +
                    self.args.weight_flux * loss_flux)
            
            loss.backward()
            
            if self.world_size > 1:
                for param in list(self.model.parameters()) + list(self.learnable_sigma_f.parameters()):
                    if param.grad is not None:
                        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                        param.grad /= self.world_size
            
            torch.nn.utils.clip_grad_norm_(
                list(self.model.parameters()) + list(self.learnable_sigma_f.parameters()),
                self.grad_clip
            )
            
            self.optimizer.step()
            
            if (epoch % self.args.print_freq == 0) and self.rank == 0:
                sigma_f_current = self.learnable_sigma_f.sigma_f.item()
                sigma_f_error = abs(sigma_f_current - self.args.nu_sigma_f[0]) if self.args.nu_sigma_f[0] > 0 else 0.0
                
                history['epoch'].append(epoch)
                history['loss'].append(loss.item())
                history['loss_pde'].append(loss_pde.item())
                history['loss_bc'].append(loss_bc.item())
                history['loss_if'].append(loss_if.item())
                history['loss_flux'].append(loss_flux.item())
                history['sigma_f'].append(sigma_f_current)
                history['sigma_f_error'].append(sigma_f_error)
                
                parts = [
                    f"ep:{epoch:5d}",
                    f"loss:{loss.item():.3e}",
                    f"pde:{loss_pde.item():.3e}",
                    f"bc:{loss_bc.item():.3e}",
                    f"if:{loss_if.item():.3e}",
                    f"flux:{loss_flux.item():.3e}",
                    f"σ_f:{sigma_f_current:.6f}",
                    f"σ_f_err:{sigma_f_error:.3e}",
                    f"lr:{current_lr:.3e}"
                ]
                print(" " + " | ".join(parts))
        
        if self.rank == 0:
            final_sigma_f = self.learnable_sigma_f.sigma_f.item()
            true_sigma_f = self.args.nu_sigma_f[0]
            rel_error = abs(final_sigma_f - true_sigma_f) / true_sigma_f if true_sigma_f > 0 else 0.0
            
            print(f"\n{'='*70}")
            print(f" INVERSE PROBLEM COMPLETED")
            print(f"{'='*70}")
            print(f" True νσ_f[0]:       {true_sigma_f:.6f}")
            print(f" Recovered νσ_f[0]: {final_sigma_f:.6f}")
            print(f" Relative error:     {rel_error:.4%}")
            print(f" Final loss:         {history['loss'][-1]:.3e}")
            print(f"{'='*70}\n")
        
        if self.rank == 0:
            return history
        return None

# ============================================================================
# 辅助函数
# ============================================================================

def build_case_dir(args):
    """构建输出目录"""
    dir_name = f"inverse_{args.bc_mode}_nmeas{args.n_flux_measurements}_{args.flux_sample_mode}_seed{args.seed}"
    base_dir = os.path.join(args.save_dir, dir_name)
    os.makedirs(base_dir, exist_ok=True)
    return base_dir

def save_results(trainer, history, case_dir):
    """保存结果"""
    if trainer.rank != 0:
        return
    
    np.savez(
        os.path.join(case_dir, "inverse_history.npz"),
        epoch=np.array(history['epoch']),
        loss=np.array(history['loss']),
        loss_pde=np.array(history['loss_pde']),
        loss_bc=np.array(history['loss_bc']),
        loss_if=np.array(history['loss_if']),
        loss_flux=np.array(history['loss_flux']),
        sigma_f=np.array(history['sigma_f']),
        sigma_f_error=np.array(history['sigma_f_error'])
    )
    
    final_sigma_f = trainer.learnable_sigma_f.sigma_f.item()
    results = {
        'recovered_sigma_f': final_sigma_f,
        'true_sigma_f': trainer.args.nu_sigma_f[0],
        'relative_error': abs(final_sigma_f - trainer.args.nu_sigma_f[0]) / trainer.args.nu_sigma_f[0],
        'k_eff': trainer.k_eff.item(),
        'final_loss': history['loss'][-1],
        'n_measurements': trainer.args.n_flux_measurements,
        'flux_sample_mode': trainer.args.flux_sample_mode
    }
    
    np.savez(os.path.join(case_dir, "inverse_results.npz"), **results)
    
    torch.save({
        'model_state_dict': trainer.model.state_dict(),
        'sigma_f_state_dict': trainer.learnable_sigma_f.state_dict(),
        'sigma_f_value': final_sigma_f,
        'k_eff': trainer.k_eff.item(),
        'args': vars(trainer.args),
        'x_measured': trainer.x_flux_measured.cpu().numpy(),
        'phi_measured': trainer.phi_flux_measured.cpu().numpy()
    }, os.path.join(case_dir, "inverse_checkpoint.pt"))
    
    print(f"\n[INFO] Results saved to {case_dir}")

# ============================================================================
# 多进程启动
# ============================================================================

def run_worker(local_rank, args):
    """Worker进程"""
    if torch.cuda.is_available():
        nprocs = torch.cuda.device_count()
    else:
        nprocs = 1
    
    os.environ['WORLD_SIZE'] = str(nprocs)
    os.environ['RANK'] = str(local_rank)
    os.environ['LOCAL_RANK'] = str(local_rank)
    
    if torch.cuda.is_available():
        total_mem_gb = torch.cuda.get_device_properties(local_rank).total_memory / (1024**3)
        print(f"[RANK {local_rank}] GPU {total_mem_gb:.1f}GB detected")
    
    _run_training(args)

def _run_training(args):
    """训练主函数"""
    global device
    
    rank, local_rank, world_size = setup_distributed(port=args.dist_port)
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.manual_seed(args.seed + rank)
        torch.cuda.manual_seed_all(args.seed)
    
    import random
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    trainer = InverseTrainer(args, rank=rank, local_rank=local_rank, world_size=world_size)
    
    history = trainer.train()
    
    case_dir = build_case_dir(args)
    save_results(trainer, history, case_dir)
    
    cleanup_ddp()

# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='INVERSE: 1D Neutron Transport - Recover Σ_f (No Normalization)')
    
    # 几何参数
    parser.add_argument('--x_end', type=float, default=1.0)
    parser.add_argument('--interfaces', type=float, nargs='+', default=[0.5, 0.6])
    
    # 已知材料截面
    parser.add_argument('--sigma_t', type=float, nargs='+', default=[1.0, 0.9, 0.8])
    parser.add_argument('--sigma_s', type=float, nargs='+', default=[0.7, 0.85, 0.75])
    parser.add_argument('--nu_sigma_f', type=float, nargs='+', default=[0.8, 0.0, 0.0])
    
    # 边界条件
    parser.add_argument('--bc_left', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_right', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_mode', type=str, default='all_hard_buffer',
                        choices=['all_hard_buffer', 'all_soft'])
    
    # 参考数据
    parser.add_argument('--flux_ref_path', type=str, default='openmc_case4_3region.npz')
    parser.add_argument('--known_keff', type=float, default=1.08181)
    
    # 通量测量点参数
    parser.add_argument('--n_flux_measurements', type=int, default=50)
    parser.add_argument('--flux_sample_mode', type=str, default='uniform',
                        choices=['uniform', 'random', 'adaptive', 'interface'])
    
    # 裂变截面初始猜测
    parser.add_argument('--nu_sigma_f_init', type=float, default=0.5)
    
    # 网络参数
    parser.add_argument('--delta', type=float, default=0.02)
    parser.add_argument('--fourier_dim', type=int, default=64)
    parser.add_argument('--n_hidden', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=5)
    parser.add_argument('--use_checkpoint', action='store_true')
    
    # 求积参数
    parser.add_argument('--quad_order_phi', type=int, default=16)
    parser.add_argument('--quad_order_eval', type=int, default=16)
    
    # 采样参数
    parser.add_argument('--n_interior', type=int, default=12000)
    parser.add_argument('--boundary_sample_ratio', type=float, default=0.1)
    parser.add_argument('--interface_sample_ratio', type=float, default=0.2)
    parser.add_argument('--n_bc_per_face', type=int, default=500)
    parser.add_argument('--interface_strip_width', type=float, default=None)
    
    # 训练参数
    parser.add_argument('--n_epochs', type=int, default=50000)
    parser.add_argument('--lr_start', type=float, default=5e-4)
    parser.add_argument('--lr_end', type=float, default=5e-6)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--seed', type=int, default=42)
    
    # 损失权重
    parser.add_argument('--weight_pde', type=float, default=1.0)
    parser.add_argument('--weight_bc', type=float, default=100.0)
    parser.add_argument('--weight_if', type=float, default=100.0)
    parser.add_argument('--weight_flux', type=float, default=50.0)
    
    # 输出
    parser.add_argument('--print_freq', type=int, default=500)
    parser.add_argument('--save_dir', type=str, default='inverse_results')
    
    # GPU配置
    parser.add_argument('--gpus', type=int, nargs='+', default=None)
    parser.add_argument('--dist_port', type=int, default=None)
    
    args = parser.parse_args()
    
    if args.gpus is not None:
        gpu_ids = ",".join(map(str, args.gpus))
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
        if 'RANK' not in os.environ:
            print(f"[Config] Using GPUs: {gpu_ids}")
    
    if args.dist_port is None:
        args.dist_port = find_free_port()
        if 'RANK' not in os.environ:
            print(f"[Config] Using port: {args.dist_port}")
    
    if 'RANK' not in os.environ:
        nprocs = torch.cuda.device_count() if torch.cuda.is_available() else 1
        if nprocs > 1:
            print(f"[SPAWN] Launching {nprocs} processes...")
            mp.spawn(run_worker, args=(args,), nprocs=nprocs, join=True)
        else:
            _run_training(args)
    else:
        _run_training(args)

if __name__ == '__main__':
    main()
