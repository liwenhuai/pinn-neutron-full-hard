#!/usr/bin/env python3
"""
train_node.py
CASE9: 1D 九材料区域中子输运正问题 PINN
★ 节点网络线性插值硬约束 + 真空buffer + 反射硬约束 + 多GPU并行 (mp.spawn)
★ 重构为内外迭代双循环结构 (Inner Loop LR Linear Decay)
★ Windows 兼容：自动选择 gloo(Linux:nccl)，无需 torchrun
★ 参照2D修改：去除DDP包装，采用手动同步梯度；去除Loss计算图内的all_reduce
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

device = None

# ============================================================
# 分布式辅助函数
# ============================================================
GPU_MEM = {0: 22, 1: 22, 2: 22, 3: 22}

def setup_distributed():
    """初始化分布式环境 (自动选择 gloo/nccl)"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
    else:
        return 0, 0, 1

    if world_size > 1:
        backend = 'gloo' if os.name == 'nt' else 'nccl'
        dist.init_process_group(
            backend=backend, rank=rank, world_size=world_size, init_method='tcp://127.0.0.1:29501'
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size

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
    """★ 仅用于标量统计值的跨进程平均 ★"""
    if world_size > 1:
        value = tensor.detach().clone()
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value = value / world_size
        return value
    return tensor

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

def leggauss_torch(order, dev):
    mu, w = leggauss(order)
    return (torch.tensor(mu, dtype=torch.float32, device=dev),
            torch.tensor(w, dtype=torch.float32, device=dev))

# 材料名称映射（用于动态生成描述）
MATERIAL_NAMES = {
    0: 'Fuel', 1: 'Clad', 2: 'Coolant', 3: 'Void', 4: 'Shield',
    5: 'Fuel', 6: 'Clad', 7: 'Coolant', 8: 'Shield'
}

def get_material_description(n_regions, sigma_t, sigma_s, nu_sigma_f):
    """根据实际材料参数动态生成材料描述"""
    materials = []
    for i in range(n_regions):
        if nu_sigma_f[i] > 0:
            mat_type = 'Fuel'
        elif sigma_t[i] < sigma_s[i]:
            mat_type = 'Coolant'
        elif sigma_s[i] / sigma_t[i] > 0.5:
            mat_type = 'Clad'
        elif sigma_t[i] < 0.1:
            mat_type = 'Void'
        else:
            mat_type = 'Shield'
        materials.append(mat_type)
    return materials

class ForwardTrainer9Region:
    def __init__(self, args, rank=0, local_rank=0, world_size=1):
        self.args = args
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.x_end = args.x_end
        self.interfaces = sorted(args.interfaces)
        self.n_regions = len(self.interfaces) + 1
        self.n_nodes = self.n_regions + 1
        self.is_hard = (args.bc_mode == 'all_hard_buffer')

        self.sigma_t = torch.tensor(args.sigma_t, dtype=torch.float32, device=device)
        self.sigma_s = torch.tensor(args.sigma_s, dtype=torch.float32, device=device)
        self.nu_sigma_f = torch.tensor(args.nu_sigma_f, dtype=torch.float32, device=device)
        self.sigma_a = self.sigma_t - self.sigma_s

        self.mu_phi, self.w_phi = leggauss_torch(args.quad_order_phi, device)
        self.n_phi = len(self.mu_phi)
        self.mu_eval, self.w_eval = leggauss_torch(args.quad_order_eval, device)
        self.n_eval = len(self.mu_eval)

        # 模型初始化前统一随机种子
        torch.manual_seed(args.seed)
        if self.is_hard:
            base_model = HardInterfaceNet1D(
                x_end=args.x_end, interfaces=args.interfaces,
                bc_left=args.bc_left, bc_right=args.bc_right,
                sigma_t=args.sigma_t, sigma_s=args.sigma_s, nu_sigma_f=args.nu_sigma_f,
                mu_phi=self.mu_phi.cpu().numpy(), w_phi=self.w_phi.cpu().numpy(),
                bc_mode='all_hard_buffer', delta=args.delta,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden, n_layers=args.n_layers,
                use_checkpoint=args.use_checkpoint
            ).to(device)
        else:
            base_model = SoftInterfaceNet1D(
                x_end=args.x_end, interfaces=args.interfaces, n_regions=self.n_regions,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden, n_layers=args.n_layers,
                use_checkpoint=args.use_checkpoint
            ).to(device)

        # ★ 参照2D逻辑：直接使用裸模型，不使用DDP包装 ★
        self.model = base_model
        self.base_model = base_model

        # 各进程使用不同种子采样
        torch.manual_seed(args.seed + self.rank)
        np.random.seed(args.seed + self.rank)

        self.keff_mode = args.keff_mode
        self.k_eff = torch.tensor(args.keff_init, dtype=torch.float32, device=device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        self.grad_clip = args.grad_clip

        self.x_eval = torch.linspace(0, self.x_end, 1000, device=device)
        phi_init = torch.sin(np.pi * self.x_eval / self.x_end) + 0.1
        self.phi_old = phi_init.detach()
        self.ref_data = None
        if args.reference and os.path.exists(args.reference):
            self.ref_data = dict(np.load(args.reference))

    def region_idx(self, x):
        """★ 使用 torch.where 避免 inplace 操作 ★"""
        idx = torch.zeros_like(x, dtype=torch.long, device=x.device)
        for i, xi in enumerate(self.interfaces):
            idx = torch.where(x > xi, torch.full_like(idx, i + 1, device=x.device), idx)
        return idx

    def sample_interior(self):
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

        x_if = self._sample_interface(n_if)
        x = torch.cat([x_uni, x_bc, x_if])
        perm = torch.randperm(x.shape[0], device=device)
        return x[perm]

    def _sample_interface(self, n_if_total):
        if n_if_total <= 0 or len(self.interfaces) == 0:
            return torch.empty(0, device=device)
        mode = self.args.interface_sample_mode
        n_per = max(n_if_total // max(len(self.interfaces), 1), 1)
        strip = self.args.interface_strip_width
        if strip is None:
            strip = min(3.0 * self.args.delta, 0.3 * self.x_end)
        all_pts = [0.0] + self.interfaces + [self.x_end]
        min_width = min(np.diff(all_pts))
        strip = min(strip, 0.5 * min_width)

        x_if_list = []
        for xi in self.interfaces:
            if mode == 'surface':
                x_if_list.append(torch.full((n_per,), xi, device=device))
            elif mode == 'strip':
                nh = n_per // 2
                x_if_list.append(xi - torch.rand(nh, device=device) * strip)
                x_if_list.append(xi + torch.rand(n_per - nh, device=device) * strip)
            elif mode == 'gaussian':
                nh = n_per // 2
                sigma = self.args.interface_gaussian_sigma
                left = xi - torch.abs(torch.randn(nh, device=device) * sigma)
                left = torch.clamp(left, xi - strip, xi)
                right = xi + torch.abs(torch.randn(n_per - nh, device=device) * sigma)
                right = torch.clamp(right, xi, xi + strip)
                x_if_list.append(left)
                x_if_list.append(right)
            elif mode == 'adaptive':
                x_if_list.extend(self._sample_interface_adaptive(xi, n_per, strip))
            else:
                raise ValueError(f"Unknown interface_sample_mode: {mode}")
        return torch.cat(x_if_list) if x_if_list else torch.empty(0, device=device)

    def _sample_interface_adaptive(self, xi, n_per, strip):
        n_candidate = max(n_per * 10, 200)
        x_cand_left = xi - torch.rand(n_candidate // 2, device=device) * strip
        x_cand_right = xi + torch.rand(n_candidate // 2, device=device) * strip
        x_cand = torch.cat([x_cand_left, x_cand_right])
        with torch.no_grad():
            n_ang_fast = min(self.n_phi, 4)
            mu_fast = self.mu_phi[:n_ang_fast]
            w_fast = self.w_phi[:n_ang_fast]
            x_rep = x_cand.repeat_interleave(n_ang_fast)
            mu_rep = mu_fast.repeat(x_cand.shape[0])
            psi = self.model(x_rep, mu_rep)
            psi_mat = psi.reshape(x_cand.shape[0], n_ang_fast)
            phi_cand = torch.sum(psi_mat * w_fast.unsqueeze(0), dim=1)
            rid = self.region_idx(x_cand)
            residual_approx = torch.abs(self.sigma_t[rid] * phi_cand - self.sigma_s[rid] * phi_cand / 2.0)
            weights = residual_approx + 1e-6
            weights = weights / weights.sum()
            indices = torch.multinomial(weights, n_per, replacement=True)
            sampled = x_cand[indices]
        return [sampled]

    def _interp_phi_old(self, x):
        if self.phi_old is None:
            return torch.ones_like(x) * 0.5
        x = torch.clamp(x, 0.0, self.x_end)
        idx = torch.searchsorted(self.x_eval.contiguous(), x) - 1
        idx = torch.clamp(idx, 0, len(self.x_eval) - 2)
        x0 = self.x_eval[idx]
        x1 = self.x_eval[idx + 1]
        t = (x - x0) / (x1 - x0 + 1e-12)
        return self.phi_old[idx] * (1.0 - t) + self.phi_old[idx + 1] * t

    def compute_pde_loss(self, x):
        N_pts = x.shape[0]
        n_ang_full = self.n_phi
        if self.args.n_angles_sub > 0 and self.args.n_angles_sub < n_ang_full:
            n_pairs_total = n_ang_full // 2
            n_pairs_sub = max(1, self.args.n_angles_sub // 2)
            pair_idx = torch.randperm(n_pairs_total, device=device)[:n_pairs_sub]
            ang_idx_neg = pair_idx
            ang_idx_pos = n_ang_full - 1 - pair_idx
            ang_idx = torch.cat([ang_idx_neg, ang_idx_pos])
            mu_phi_sub = self.mu_phi[ang_idx]
            w_phi_sub = self.w_phi[ang_idx] * (2.0 / self.w_phi[ang_idx].sum())
            n_ang_sub = len(ang_idx)
        else:
            mu_phi_sub = self.mu_phi
            w_phi_sub = self.w_phi
            n_ang_sub = n_ang_full

        n_rand = self.args.n_mu_rand
        n_total = n_ang_sub + n_rand
        mu_sn = mu_phi_sub.repeat(N_pts)
        if n_rand > 0:
            mu_rand = (torch.rand(N_pts, n_rand, device=device) * 2 - 1).reshape(-1)
            mu_all = torch.cat([mu_sn, mu_rand])
        else:
            mu_all = mu_sn

        x_all = x.repeat_interleave(n_total).requires_grad_(True)
        psi_all = self.model(x_all, mu_all)
        psi_sn = psi_all[:N_pts * n_ang_sub].reshape(N_pts, n_ang_sub)
        phi = torch.sum(psi_sn * w_phi_sub.unsqueeze(0), dim=1)

        grads = torch.autograd.grad(psi_all, x_all, grad_outputs=torch.ones_like(psi_all), create_graph=True)[0]
        stream = mu_all * grads

        absorption = torch.zeros_like(psi_all)
        source = torch.zeros_like(psi_all)
        rid_all = self.region_idx(x).repeat_interleave(n_total)
        phi_old_x = self._interp_phi_old(x_all)

        for i in range(self.n_regions):
            mask = (rid_all == i)
            if not mask.any():
                continue
            absorption[mask] = self.sigma_t[i] * psi_all[mask]
            src = (self.sigma_s[i] * phi_old_x[mask] + self.nu_sigma_f[i] * phi_old_x[mask] / self.k_eff) / 2.0
            source[mask] = src

        residual = stream + absorption - source

        loss_pde = torch.tensor(0.0, device=device)  # ✅ 修复：初始化为标量
        
        for i in range(self.n_regions):
            mask = (rid_all == i)
            if mask.any():
                loss_pde = loss_pde + (residual[mask] ** 2).mean()

        # ★ 去除计算图内的 reduce_mean ★
        return loss_pde, phi

    def compute_bc_loss(self):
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

        # ★ 去除计算图内的 reduce_mean ★
        return bc_loss

    def compute_interface_loss(self):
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

            # ★ 使用 self.model 而非 base_model.shared_net ★
            psi_left = self.model(x_rep, mu_rep, head_idx=k - 1)
            psi_right = self.model(x_rep, mu_rep, head_idx=k)

            loss_psi = ((psi_left - psi_right) ** 2).mean()
            loss_if = loss_if + loss_psi

            phi_left = torch.sum(psi_left.reshape(n_sample, n_ang) * self.w_phi.unsqueeze(0), dim=1)
            phi_right = torch.sum(psi_right.reshape(n_sample, n_ang) * self.w_phi.unsqueeze(0), dim=1)
            loss_phi = ((phi_left - phi_right) ** 2).mean()
            loss_if = loss_if + 0.1 * loss_phi

        # ★ 去除计算图内的 reduce_mean ★
        return loss_if

    def compute_norm_loss(self):
        if self.is_hard:
            return torch.tensor(0.0, device=device)
        x_eval = torch.linspace(0, self.x_end, 200, device=device)
        N_pts = x_eval.shape[0]
        psi_rep = self.model(x_eval.repeat_interleave(self.n_eval), self.mu_eval.repeat(N_pts))
        psi_mat = psi_rep.reshape(N_pts, self.n_eval)
        phi = torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)
        integral = torch.trapz(phi, x_eval)
        return (integral - 1.0) ** 2

    def evaluate_scalar_flux(self, x):
        N_pts = x.shape[0]
        with torch.no_grad():
            psi_rep = self.model(x.repeat_interleave(self.n_eval), self.mu_eval.repeat(N_pts))
            psi_mat = psi_rep.reshape(N_pts, self.n_eval)
            return torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)

    def compute_leakage(self):
        with torch.no_grad():
            leak = 0.0
            n = 1000
            if self.args.bc_left == 'V':
                x0 = torch.zeros(n, device=device)
                mask = self.mu_eval < 0
                mu_out = self.mu_eval[mask]
                w_out = self.w_eval[mask]
                if len(mu_out) > 0:
                    psi = self.model(x0.repeat_interleave(len(mu_out)), mu_out.repeat(n)).reshape(n, len(mu_out))
                    leak += (torch.abs(mu_out) * w_out * psi).sum() / n
            if self.args.bc_right == 'V':
                x1 = torch.full((n,), self.x_end, device=device)
                mask = self.mu_eval > 0
                mu_out = self.mu_eval[mask]
                w_out = self.w_eval[mask]
                if len(mu_out) > 0:
                    psi = self.model(x1.repeat_interleave(len(mu_out)), mu_out.repeat(n)).reshape(n, len(mu_out))
                    leak += (mu_out * w_out * psi).sum() / n
            return leak

    def update_keff_iterative(self, out_idx):
        phi_eval = self.evaluate_scalar_flux(self.x_eval)
        phi_eval_nonneg = torch.clamp(phi_eval, min=0.0)
        phi_mean = phi_eval_nonneg.mean().clamp(min=1e-6)
        phi_norm = phi_eval_nonneg / phi_mean
        self.phi_old = phi_norm.detach()

        rid = self.region_idx(self.x_eval)
        dx = self.x_end / (len(self.x_eval) - 1)
        #production = torch.sum(self.nu_sigma_f[rid] * phi_eval_nonneg) * dx
        #absorption = torch.sum(self.sigma_a[rid] * phi_eval_nonneg) * dx

        production = torch.trapz(self.nu_sigma_f[rid] * phi_eval_nonneg, self.x_eval)
        absorption = torch.trapz(self.sigma_a[rid] * phi_eval_nonneg, self.x_eval)

        leak = self.compute_leakage()

        production = reduce_mean(production, self.world_size)
        absorption = reduce_mean(absorption, self.world_size)
        leak = reduce_mean(leak, self.world_size)

        total_loss = absorption + leak
        if total_loss > 1e-12:
            k_new = production / total_loss
            self.k_eff.data.lerp_(k_new, self.args.keff_damping)
            if self.rank == 0:
                print(f" [k-eff] out_idx={out_idx:5d} | k_new={k_new.item():.5f} | k_eff={self.k_eff.item():.5f} | leak={leak:.3e}")

    def compute_rmse(self):
        if self.ref_data is None:
            return None, None, None
        with torch.no_grad():
            x_ref = torch.tensor(self.ref_data['x'], dtype=torch.float32, device=device)
            phi_ref = torch.tensor(self.ref_data['scalar_flux'], dtype=torch.float32, device=device)
            phi_ref = phi_ref / phi_ref.mean()
            
            phi_pinn = self.evaluate_scalar_flux(x_ref)
            rmse = torch.sqrt(((phi_pinn - phi_ref) ** 2).mean()).item()
            rel_rmse = (torch.abs(phi_pinn - phi_ref) / (torch.abs(phi_ref) + 1e-12)).mean().item()
            keff_ref = self.ref_data.get('keff', None)
            keff_err = abs(self.k_eff.item() - keff_ref) / keff_ref if keff_ref else None
            return rmse, rel_rmse, keff_err

    def train(self):
        materials = get_material_description(self.n_regions, self.args.sigma_t, self.args.sigma_s, self.args.nu_sigma_f)
        material_desc = "->".join(materials)
        if self.rank == 0:
            print(f"\n{'='*70}")
            print(f" CASE9 Forward | Regions: {self.n_regions} | Nodes: {self.n_nodes} | Interfaces: {self.interfaces}")
            print(f" BC mode: {self.args.bc_mode} | Keff mode: {self.keff_mode}")
            print(f" Structure: Outer Loop (keff update) + Inner Loop (NN train, LR Linear Decay)")
            print(f" BC: L={self.args.bc_left} | R={self.args.bc_right}")
            print(f" Materials: [{material_desc}]")
            print(f" DDP World Size: {self.world_size} (backend={'gloo' if os.name=='nt' else 'nccl'})")
            print(f"{'='*70}\n")

        history = {
            'epoch': [], 'loss': [], 'loss_pde': [], 'loss_bc': [], 'loss_if': [], 'loss_norm': [],
            'k_eff': [], 'flux_rmse': [], 'flux_rel_rmse': [], 'keff_err': []
        }
        global_epoch = 0

        for out_idx in range(self.args.n_outer_iters):
            if out_idx == 0 and self.rank == 0:
                self.verify_hard_constraints(n_check=5000)
            lr_start = self.args.lr
            lr_end = self.args.lr * 0.05

            if out_idx > 0:
                self.update_keff_iterative(out_idx)

            for inner_step in range(self.args.n_inner_iters):
                progress = inner_step / self.args.n_inner_iters
                current_lr = lr_start + (lr_end - lr_start) * progress
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = current_lr

                self.optimizer.zero_grad()
                x = self.sample_interior()

                loss_pde, phi = self.compute_pde_loss(x)
                loss_bc = self.compute_bc_loss()
                loss_if = self.compute_interface_loss()
                loss_norm = torch.tensor(0.0, device=device)
                norm_weight = 0.0

                if self.is_hard:
                    bc_weight, if_weight = 100.0, 100.0
                else:
                    bc_weight, if_weight = 100.0, 100.0

                loss = loss_pde + bc_weight * loss_bc + if_weight * loss_if + norm_weight * loss_norm
                loss.backward()

                # ★ 参照2D逻辑：手动跨进程同步梯度 ★
                if self.world_size > 1:
                    for param in self.model.parameters():
                        if param.grad is not None:
                            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                            param.grad /= self.world_size

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

                if (global_epoch % 500 == 0) and self.rank == 0:
                    rmse, rel_rmse, keff_err = self.compute_rmse()
                    history['epoch'].append(global_epoch)
                    history['k_eff'].append(self.k_eff.item())
                    history['loss'].append(loss.item())
                    history['loss_pde'].append(loss_pde.item())
                    history['loss_bc'].append(loss_bc.item())
                    history['loss_if'].append(loss_if.item())
                    history['loss_norm'].append(loss_norm.item())
                    history['flux_rmse'].append(rmse if rmse else 0.0)
                    history['flux_rel_rmse'].append(rel_rmse if rel_rmse else 0.0)
                    history['keff_err'].append(keff_err if keff_err else 0.0)

                    parts = [
                        f"ep:{global_epoch:5d}", f"k:{self.k_eff.item():.5f}", f"loss:{loss.item():.3e}",
                        f"pde:{loss_pde.item():.3e}", f"bc:{loss_bc.item():.3e}", f"if:{loss_if.item():.3e}",
                        f"norm:{loss_norm.item():.3e} lr:{current_lr:.3e}"
                    ]
                    if rmse is not None:
                        parts.append(f"rmse:{rmse:.3e}")
                        parts.append(f"rel:{rel_rmse:.3e}")
                    print(" " + " | ".join(parts))
                global_epoch += 1

        if self.rank == 0:
            return history
        return None

    def save_reference(self, filepath):
        if self.rank != 0:
            return
        with torch.no_grad():
            x_eval = torch.linspace(0, self.x_end, 400, device=device)
            phi_eval = self.evaluate_scalar_flux(x_eval)
            phi_eval = phi_eval / phi_eval.mean()
            np.savez(
                filepath, x=x_eval.cpu().numpy(), scalar_flux=phi_eval.cpu().numpy(), keff=self.k_eff.item(),
                interfaces=np.array(self.interfaces), sigma_t=np.array(self.args.sigma_t),
                sigma_s=np.array(self.args.sigma_s), nu_sigma_f=np.array(self.args.nu_sigma_f),
                x_end=self.x_end, bc_left=self.args.bc_left, bc_right=self.args.bc_right
            )
            print(f"\n Reference saved: {filepath}")

    def save_checkpoint(self, filepath, epoch):
        if self.rank != 0:
            return
        ckpt = {
            'epoch': epoch, 'model_state_dict': self.model.state_dict(), 'optimizer_state_dict': self.optimizer.state_dict(),
            'k_eff': self.k_eff.item(), 'args': vars(self.args), 'interfaces': self.interfaces,
            'n_regions': self.n_regions, 'n_nodes': self.n_nodes
        }
        torch.save(ckpt, filepath)
        print(f" Checkpoint saved: {filepath}")

    def save_history(self, save_dir, case_name, history):
        if self.rank != 0 or history is None:
            return
        os.makedirs(save_dir, exist_ok=True)
        np.savez(
            os.path.join(save_dir, f"{case_name}_history.npz"),
            epoch=np.array(history['epoch']), k_eff=np.array(history['k_eff']), loss=np.array(history['loss']),
            loss_pde=np.array(history['loss_pde']), loss_bc=np.array(history['loss_bc']), loss_if=np.array(history['loss_if']),
            loss_norm=np.array(history['loss_norm']), flux_rmse=np.array(history['flux_rmse']),
            flux_rel_rmse=np.array(history['flux_rel_rmse']), keff_err=np.array(history['keff_err'])
        )

    def verify_hard_constraints(self, n_check=5000):
        if not self.is_hard or self.rank != 0:
            return
        print("\n" + "=" * 65)
        print(f" 1D Node Network Hard Constraint Verification (v1.3 mp.spawn)")
        print(f" Regions: {self.n_regions} / Nodes: {self.n_nodes}")
        print("=" * 65)
        with torch.no_grad():
            test_mus = [-0.8, -0.3, 0.3, 0.8]
            for mu_val in test_mus:
                mu = torch.full((n_check,), mu_val, device=device)
                print(f"\n [Verifying mu = {mu_val:.2f}]")
                for k, xi in enumerate(self.interfaces, start=1):
                    x_left = torch.full((n_check,), xi - 1e-6, device=device)
                    x_right = torch.full((n_check,), xi + 1e-6, device=device)
                    psi_l = self.model(x_left, mu)
                    psi_r = self.model(x_right, mu)
                    diff = (psi_l - psi_r).abs().max()
                    print(f" x={xi:.3f} (R{k-1}<->R{k}): max|dpsi| = {diff:.3e}")

            print("\n [Verifying Boundaries]")
            if self.args.bc_right == 'V':
                x_s = torch.full((n_check,), self.x_end, device=device)
                mask = self.mu_eval < 0
                if mask.any():
                    mu_in = self.mu_eval[mask][:1].expand(n_check)
                    psi_b = self.model(x_s, mu_in)
                    print(f" BC Right (V): max|psi| = {psi_b.abs().max():.3e}")
            if self.args.bc_left == 'V':
                x_s = torch.zeros(n_check, device=device)
                mask = self.mu_eval > 0
                if mask.any():
                    mu_in = self.mu_eval[mask][:1].expand(n_check)
                    psi_b = self.model(x_s, mu_in)
                    print(f" BC Left (V): max|psi| = {psi_b.abs().max():.3e}")
            if self.args.bc_left == 'R':
                x_s = torch.zeros(n_check, device=device)
                mu_pos = self.mu_eval[:1].abs().expand(n_check)
                psi_p = self.model(x_s, mu_pos)
                psi_n = self.model(x_s, -mu_pos)
                print(f" BC Left (R): max|dpsi| = {(psi_p - psi_n).abs().max():.3e}")
            if self.args.bc_right == 'R':
                x_s = torch.full((n_check,), self.x_end, device=device)
                mu_pos = self.mu_eval[:1].abs().expand(n_check)
                psi_p = self.model(x_s, mu_pos)
                psi_n = self.model(x_s, -mu_pos)
                print(f" BC Right (R): max|dpsi| = {(psi_p - psi_n).abs().max():.3e}")
            print("=" * 65 + "\n")

def build_case_dir(args):
    if_tag = "_".join([f"{v:.2f}" for v in args.interfaces]) if args.interfaces else "none"
    dir_name = f"case4_{args.bc_mode}_seed{args.seed}"
    base_dir = os.path.join(args.save_dir, dir_name)
    os.makedirs(base_dir, exist_ok=True)
    return base_dir

def load_reference(ref_path):
    if not os.path.exists(ref_path):
        return None
    return dict(np.load(ref_path))

# ============================================================
# Windows 多进程启动入口
# ============================================================
def run_worker(local_rank, args):
    global GPU_MEM
    if torch.cuda.is_available():
        nprocs = torch.cuda.device_count()
        GPU_MEM = {i: torch.cuda.get_device_properties(i).total_memory / (1024**3) for i in range(nprocs)}
    else:
        nprocs = 1
        GPU_MEM = {0: 1}
    os.environ['WORLD_SIZE'] = str(nprocs)
    os.environ['RANK'] = str(local_rank)
    os.environ['LOCAL_RANK'] = str(local_rank)
    if torch.cuda.is_available():
        total_mem_gb = torch.cuda.get_device_properties(local_rank).total_memory / (1024**3)
        print(f"[RANK {local_rank}] GPU {total_mem_gb:.1f}GB detected")
    _run_training(args)

def _run_training(args):
    global device
    rank, local_rank, world_size = setup_distributed()
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    import random
    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    n_reg = len(args.interfaces) + 1
    assert len(args.sigma_t) == n_reg
    assert len(args.sigma_s) == n_reg
    assert len(args.nu_sigma_f) == n_reg

    case_dir = build_case_dir(args)
    if rank == 0:
        print(f"\n[SETUP] Case directory: {case_dir}")

    ref_2 = load_reference(args.reference)
    if ref_2 and rank == 0:
        print(f"[INFO] ref: keff={ref_2['keff']:.5f}")

    trainer = ForwardTrainer9Region(args, rank=rank, local_rank=local_rank, world_size=world_size)
    history = trainer.train()

    if rank == 0:
        ref_path = os.path.join(case_dir, args.output)
        trainer.save_reference(ref_path)
        case_name = f"case9_{args.bc_mode}_keff{args.keff_mode[:4]}_seed{args.seed}"
        trainer.save_history(case_dir, case_name, history)
        ckpt_path = os.path.join(case_dir, f"{case_name}_final_ckpt.pt")
        trainer.save_checkpoint(ckpt_path, args.n_outer_iters * args.n_inner_iters)
        with open(os.path.join(case_dir, "config.txt"), "w") as f:
            for k, v in sorted(vars(args).items()):
                f.write(f"{k}: {v}\n")
            f.write(f"\ncase_dir: {case_dir}\n")
            f.write(f"n_regions: {n_reg}\n")
            f.write(f"n_nodes: {n_reg + 1}\n")
            if history:
                f.write(f"final_k_eff: {history['k_eff'][-1]:.6f}\n")
                f.write(f"final_pde_loss: {history['loss_pde'][-1]:.3e}\n")
                f.write(f"final_flux_rmse: {history['flux_rmse'][-1]:.3e}\n")
        print("\n" + "=" * 70)
        print(f" CASE9 Forward Completed")
        print(f" Directory: {case_dir}")
        print("=" * 70)
    cleanup_ddp()

def main():
    parser = argparse.ArgumentParser(description='CASE9: 1D Forward PINN (Outer/Inner Loops)')
    parser.add_argument('--x_end', type=float, default=1.0)
    parser.add_argument('--interfaces', type=float, nargs='+', default=[0.50, 0.6])
    parser.add_argument('--sigma_t', type=float, nargs='+', default=[1.0, 0.9, 0.8])
    parser.add_argument('--sigma_s', type=float, nargs='+', default=[0.7, 0.85, 0.75])
    parser.add_argument('--nu_sigma_f', type=float, nargs='+', default=[0.8, 0.0, 0.0])
    parser.add_argument('--bc_left', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_right', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_mode', type=str, default='all_hard_buffer', choices=['all_hard_buffer', 'all_soft'])
    parser.add_argument('--interface_sample_mode', type=str, default='strip', choices=['surface', 'strip', 'gaussian', 'adaptive'])
    parser.add_argument('--interface_strip_width', type=float, default=None)
    parser.add_argument('--interface_gaussian_sigma', type=float, default=0.01)
    parser.add_argument('--adaptive_update_freq', type=int, default=1000)
    parser.add_argument('--keff_mode', type=str, default='iterative', choices=['iterative'])
    parser.add_argument('--keff_init', type=float, default=1.0)
    parser.add_argument('--n_outer_iters', type=int, default=20)
    parser.add_argument('--n_inner_iters', type=int, default=2000)
    parser.add_argument('--keff_damping', type=float, default=0.3)
    parser.add_argument('--norm_weight', type=float, default=1000.0)
    parser.add_argument('--delta', type=float, default=0.02)
    parser.add_argument('--fourier_dim', type=int, default=64)
    parser.add_argument('--n_hidden', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=5)
    parser.add_argument('--n_interior', type=int, default=12000)
    parser.add_argument('--boundary_sample_ratio', type=float, default=0.1)
    parser.add_argument('--interface_sample_ratio', type=float, default=0.2)
    parser.add_argument('--n_bc_per_face', type=int, default=500)
    parser.add_argument('--n_mu_rand', type=int, default=0)
    parser.add_argument('--n_angles_sub', type=int, default=0, help='Number of angles to sample per step. 0 for full.')
    parser.add_argument('--use_checkpoint', action='store_true', help='Enable gradient checkpointing')
    parser.add_argument('--quad_order_phi', type=int, default=16)
    parser.add_argument('--quad_order_eval', type=int, default=16)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--reference', type=str, default="openmc_case4_3region.npz")
    parser.add_argument('--output', type=str, default='output.npz')
    parser.add_argument('--save_dir', type=str, default='case9_results')
    parser.add_argument('--seed', type=int, default=42)
    # ============================================================
    # ★ 修改点 1: 添加 --gpus 参数
    # ============================================================
    parser.add_argument('--gpus', type=int, nargs='+', default=None, 
                        help='指定使用的GPU ID列表，例如: --gpus 0 2 3')



    args = parser.parse_args()

    # ============================================================
    # ★ 修改点 2: 在初始化分布式之前设置环境变量
    # ============================================================
    if args.gpus is not None:
        # 将列表 [0, 2, 3] 转换为字符串 "0,2,3"
        gpu_ids = ",".join(map(str, args.gpus))
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
        if 'RANK' not in os.environ: # 只在主进程打印一次
            print(f"[Config] Using specific GPUs: {gpu_ids}")
    else:
        if 'RANK' not in os.environ and torch.cuda.is_available():
            print(f"[Config] Using all available GPUs: {torch.cuda.device_count()}")
    # ============================================================



    if 'RANK' not in os.environ:
        nprocs = torch.cuda.device_count() if torch.cuda.is_available() else 1
        if nprocs > 1:
            print(f"[SPAWN] Launching {nprocs} processes via mp.spawn...")
            mp.spawn(run_worker, args=(args,), nprocs=nprocs, join=True)
        else:
            _run_training(args)
    else:
        _run_training(args)

if __name__ == '__main__':
    main()
