#!/usr/bin/env python3
"""
train_2d_4region_inverse_keff.py - 2D 四区域单群中子输运 PINN 反问题（含瑞利商 k_eff 约束）
【修改】删除测量归一化选项；keff 计算改用规则网格 + 梯形积分，保留绝对幅度约束。
【新增】独立 --plot_freq 参数，定期同步保存 .pt 模型与通量对比图。
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.amp import autocast, GradScaler
from scipy.special import roots_legendre
from net2d_4region import HardInterfaceNet2D, SoftInterfaceNet2D
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

device = None

# ============================================================
# 分布式辅助函数
# ============================================================
GPU_MEM = {0: 20, 1: 22, 2: 22, 3: 22}

def setup_distributed():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
    else:
        return 0, 0, 1

    if world_size > 1:
        backend = 'gloo' if os.name == 'nt' else 'nccl'
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            init_method='tcp://127.0.0.1:29500'
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size

def get_local_chunk_size(total_size, rank, world_size):
    if world_size == 1:
        return total_size
    ratios = [GPU_MEM.get(i, 1) for i in range(world_size)]
    total = sum(ratios)
    base = int(total_size * ratios[rank] / total)
    if rank == world_size - 1:
        base += total_size - sum(int(total_size * ratios[i] / total) for i in range(world_size))
    return max(base, 1)

def reduce_mean(tensor, world_size):
    if world_size > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= world_size
    return tensor

# ============================================================
# 纯 2D 平面运动模型角度离散
# ============================================================
def generate_standard_sn_angles_2d_np(sn_order):
    xi, wi = roots_legendre(sn_order)
    angles_q1 = (xi + 1) * np.pi / 4
    weights_q1 = wi * np.pi / 4

    all_angles = []
    all_weights = []
    all_angles.append(angles_q1)
    all_weights.append(weights_q1)
    all_angles.append(np.pi - angles_q1)
    all_weights.append(weights_q1)
    all_angles.append(np.pi + angles_q1)
    all_weights.append(weights_q1)
    all_angles.append(2 * np.pi - angles_q1)
    all_weights.append(weights_q1)

    phi_a = np.concatenate(all_angles)
    w = np.concatenate(all_weights)
    mu_x = np.cos(phi_a)
    mu_y = np.sin(phi_a)

    w_sum = w.sum()
    assert abs(w_sum - 2 * np.pi) < 1e-10, f"Weight sum {w_sum} != 2*pi"
    return mu_x, mu_y, w, phi_a

def generate_uniform_angles_2d_np(n_angles):
    phi_a = np.linspace(0, 2 * np.pi, n_angles + 1)[:-1] + np.pi / n_angles
    mu_x = np.cos(phi_a)
    mu_y = np.sin(phi_a)
    w = np.full(n_angles, 2 * np.pi / n_angles)
    return mu_x, mu_y, w, phi_a

def generate_sn_angles_2d(sn_order, dev, angle_method='standard_sn'):
    if angle_method == 'standard_sn':
        mu_x_np, mu_y_np, w_np, phi_a_np = generate_standard_sn_angles_2d_np(sn_order)
    elif angle_method == 'uniform':
        mu_x_np, mu_y_np, w_np, phi_a_np = generate_uniform_angles_2d_np(sn_order)
    else:
        raise ValueError(f"Unknown angle_method: {angle_method}")

    mu_x = torch.tensor(mu_x_np, device=dev, dtype=torch.float32)
    mu_y = torch.tensor(mu_y_np, device=dev, dtype=torch.float32)
    w = torch.tensor(w_np, device=dev, dtype=torch.float32)

    w_sum = w.sum().item()
    assert abs(w_sum - 2 * np.pi) < 1e-5, f"Weight sum {w_sum} != 2*pi"
    return mu_x, mu_y, w

# ============================================================
# 反问题 Trainer（含瑞利商 k_eff 约束）
# ============================================================
class InverseTrainer2D:
    def __init__(self, args, rank=0, local_rank=0, world_size=1):
        self.args = args
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.x_end = args.x_end
        self.y_end = args.y_end
        self.interfaces_x = sorted(args.interfaces_x)
        self.interfaces_y = sorted(args.interfaces_y)
        self.n_regions_x = len(self.interfaces_x) + 1
        self.n_regions_y = len(self.interfaces_y) + 1
        self.n_regions = self.n_regions_x * self.n_regions_y
        self.is_hard = (args.bc_mode == 'all_hard_buffer')

        # 固定材料参数（除第一区域裂变截面外）
        self.sigma_t_true = torch.tensor(args.sigma_t, dtype=torch.float32, device=device)
        self.sigma_s_true = torch.tensor(args.sigma_s, dtype=torch.float32, device=device)
        self.sigma_t = self.sigma_t_true * (1.0 + args.sigma_t_model_bias)
        self.sigma_s = self.sigma_s_true * (1.0 + args.sigma_s_model_bias)
        if torch.any(self.sigma_t <= 0) or torch.any(self.sigma_s < 0) or torch.any(self.sigma_t < self.sigma_s):
            raise ValueError('Biased model cross sections must satisfy sigma_t >= sigma_s >= 0 and sigma_t > 0')
        self.nu_sigma_f_base = torch.tensor(args.nu_sigma_f, dtype=torch.float32, device=device)
        self.infer_regions = [int(r) for r in args.infer_regions]
        if not self.infer_regions or len(set(self.infer_regions)) != len(self.infer_regions):
            raise ValueError('infer_regions must be nonempty and unique')
        if any(r < 0 or r >= self.n_regions or args.nu_sigma_f[r] <= 0 for r in self.infer_regions):
            raise ValueError('Only existing fissile regions can be inferred')
        if len(args.nu_sigma_f_init) != len(self.infer_regions):
            raise ValueError('Provide one initial value per inferred region')
        self.nu_sigma_f_unknown = nn.Parameter(torch.tensor(
            args.nu_sigma_f_init, dtype=torch.float32, device=device))
        self.infer_regions_tensor = torch.tensor(self.infer_regions, dtype=torch.long, device=device)
        self.sigma_a = self.sigma_t - self.sigma_s

        # 2D 角度离散
        self.mu_x, self.mu_y, self.w = generate_sn_angles_2d(
            args.sn_order, device, angle_method=args.angle_method
        )
        self.n_angles = len(self.mu_x)
        self.mu_eval_x, self.mu_eval_y, self.w_eval = self.mu_x, self.mu_y, self.w
        self.n_eval_angles = len(self.mu_eval_x)

        if self.rank == 0:
            print(f" [ANGLES] method={args.angle_method}, sn_order={args.sn_order}, "
                  f"n_angles={self.n_angles}, w_sum={self.w.sum().item():.6f} (2pi={2*np.pi:.6f})")

        # ========== 加载参考数据 & 提取测量点 ==========
        self.ref_data = False
        self.phi_meas = None
        self.x_meas = None
        self.y_meas = None
        self.keff_ref = args.keff_ref

        if os.path.exists(args.ref_path):
            if self.rank == 0:
                print(f"[REF] Loading reference data from {args.ref_path}")
            ref_npz = np.load(args.ref_path)
            self.ref_x = torch.tensor(ref_npz['x'], dtype=torch.float32, device=device)
            self.ref_y = torch.tensor(ref_npz['y'], dtype=torch.float32, device=device)
            if 'scalar_flux' in ref_npz:
                ref_phi = torch.tensor(ref_npz['scalar_flux'], dtype=torch.float32, device=device)
            else:
                ref_phi = torch.tensor(ref_npz['phi'], dtype=torch.float32, device=device)

            if 'keff' in ref_npz and args.keff_ref <= 0:
                self.keff_ref = float(ref_npz['keff'])

            if self.rank == 0:
                print(f"[REF] Reference k_eff = {self.keff_ref:.6f}")

            nx_ref, ny_ref = ref_phi.shape
            n_meas = int(args.n_measurements)
            if n_meas <= 0 or n_meas > nx_ref * ny_ref:
                raise ValueError('n_measurements outside the reference grid')
            layout_rng = np.random.default_rng(args.seed + 91007)
            if args.measurement_layout == 'uniform':
                n_side = int(np.ceil(np.sqrt(n_meas)))
                ix = np.linspace(0, nx_ref - 1, n_side, dtype=int)
                iy = np.linspace(0, ny_ref - 1, n_side, dtype=int)
                ix_grid, iy_grid = np.meshgrid(ix, iy, indexing='ij')
                candidates = np.column_stack((ix_grid.ravel(), iy_grid.ravel()))
                take = np.linspace(0, len(candidates) - 1, n_meas).round().astype(int)
                selected = candidates[take]
            else:
                candidates = np.column_stack(np.unravel_index(
                    np.arange(nx_ref * ny_ref), (nx_ref, ny_ref)))
                candidate_x = self.ref_x[candidates[:, 0]].detach().cpu().numpy()
                candidate_y = self.ref_y[candidates[:, 1]].detach().cpu().numpy()
                # Match region_idx(..., side='left') exactly when auditing coverage.
                candidate_rx = np.searchsorted(self.interfaces_x, candidate_x, side='left')
                candidate_ry = np.searchsorted(self.interfaces_y, candidate_y, side='left')
                candidate_regions = candidate_rx * self.n_regions_y + candidate_ry
                inferred_mask = np.isin(candidate_regions, self.infer_regions)
                if args.measurement_layout == 'outside_target':
                    # Legacy single-region arm: retain its original sampling sequence.
                    target = ((self.ref_x[candidates[:, 0]] < self.interfaces_x[0]) &
                              (self.ref_y[candidates[:, 1]] < self.interfaces_y[0])).cpu().numpy()
                    candidates = candidates[~target]
                elif args.measurement_layout == 'outside_inferred':
                    candidates = candidates[~inferred_mask]
                elif args.measurement_layout == 'target_sparse':
                    if not 0.0 <= args.target_sensor_fraction <= 1.0:
                        raise ValueError('target_sensor_fraction must be in [0, 1]')
                    inside = candidates[inferred_mask]
                    outside = candidates[~inferred_mask]
                    n_inside = int(round(n_meas * args.target_sensor_fraction))
                    n_outside = n_meas - n_inside
                    if n_inside > len(inside) or n_outside > len(outside):
                        raise ValueError('Not enough sensors for the requested target-sparse layout')
                    selected_inside = inside[layout_rng.choice(len(inside), n_inside, replace=False)]
                    selected_outside = outside[layout_rng.choice(len(outside), n_outside, replace=False)]
                    selected = np.concatenate((selected_inside, selected_outside), axis=0)
                    selected = selected[layout_rng.permutation(n_meas)]
                    candidates = None  # Mark that stratified selection has already occurred.
                elif args.measurement_layout != 'random':
                    raise ValueError(f'Unknown measurement layout: {args.measurement_layout}')
                if candidates is not None:
                    if n_meas > len(candidates):
                        raise ValueError('Not enough sensors available for requested layout')
                    selected = candidates[layout_rng.choice(len(candidates), n_meas, replace=False)]
            ix_flat, iy_flat = selected[:, 0], selected[:, 1]
            selected_x = self.ref_x[ix_flat].detach().cpu().numpy()
            selected_y = self.ref_y[iy_flat].detach().cpu().numpy()
            selected_rx = np.searchsorted(self.interfaces_x, selected_x, side='left')
            selected_ry = np.searchsorted(self.interfaces_y, selected_y, side='left')
            selected_regions = selected_rx * self.n_regions_y + selected_ry
            self.sensor_region_counts = {str(r): int(np.sum(selected_regions == r))
                                         for r in range(self.n_regions)}
            self.sensor_target_fraction = float(np.mean(np.isin(selected_regions, self.infer_regions)))
            self.x_meas = self.ref_x[ix_flat].clone()
            self.y_meas = self.ref_y[iy_flat].clone()
            self.phi_meas_clean = ref_phi[ix_flat, iy_flat].clone()
            noise_rng = np.random.default_rng(args.seed + 12011)
            noise = torch.tensor(noise_rng.standard_normal(n_meas), dtype=torch.float32, device=device)
            self.phi_meas = self.phi_meas_clean * (1.0 + args.noise_level * noise)

            if self.rank == 0:
                print(f"[MEAS] {n_meas} points, layout={args.measurement_layout}, noise={args.noise_level}")
                print(f"       region counts={self.sensor_region_counts}; "
                      f"inferred-region fraction={self.sensor_target_fraction:.6f}")
                print(f"       phi_meas range: [{self.phi_meas.min():.4f}, {self.phi_meas.max():.4f}]")

            # 预计算测量扩展张量
            n_ang = self.n_eval_angles
            self.x_meas_rep = self.x_meas.repeat_interleave(n_ang)
            self.y_meas_rep = self.y_meas.repeat_interleave(n_ang)
            
            self.mu_x_meas_rep = self.mu_eval_x.repeat(n_meas)  # ✅ 整个角度数组重复
            self.mu_y_meas_rep = self.mu_eval_y.repeat(n_meas)

            self.ref_phi = ref_phi
            X_ref, Y_ref = torch.meshgrid(self.ref_x, self.ref_y, indexing='ij')
            self.ref_X_flat = X_ref.reshape(-1)
            self.ref_Y_flat = Y_ref.reshape(-1)

            ref_npz.close()
            self.ref_data = True
        else:
            raise FileNotFoundError(f"Reference file {args.ref_path} not found.")

        self.keff_true = float(self.keff_ref)
        self.keff_ref = self.keff_true * (1.0 + args.keff_bias)
        if self.keff_ref <= 0:
            raise ValueError('Biased k_eff must remain positive')

        # ========== 网络初始化 ==========
        if self.is_hard:
            self.model = HardInterfaceNet2D(
                x_end=args.x_end, y_end=args.y_end,
                interfaces_x=args.interfaces_x, interfaces_y=args.interfaces_y,
                bc_left=args.bc_left, bc_right=args.bc_right,
                bc_bottom=args.bc_bottom, bc_top=args.bc_top,
                sigma_t=args.sigma_t, sigma_s=args.sigma_s, nu_sigma_f=args.nu_sigma_f,
                bc_mode='all_hard_buffer', delta=args.delta,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden,
                n_layers=args.n_layers, sigma=args.fourier_sigma, vacuum_mode=args.vacuum_mode
            ).to(device)
        else:
            self.model = SoftInterfaceNet2D(
                x_end=args.x_end, y_end=args.y_end,
                interfaces_x=args.interfaces_x, interfaces_y=args.interfaces_y,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden,
                n_layers=args.n_layers, sigma=args.fourier_sigma
            ).to(device)

        # ========== 优化器 ==========
        self.base_lr = args.lr
        self.optimizer = torch.optim.Adam(
            list(self.model.parameters()) + [self.nu_sigma_f_unknown],
            lr=args.lr, weight_decay=args.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=1.0, end_factor=0.1, total_iters=args.epochs
        )

        self.amp_dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16,
                          'fp32': None}[args.amp_dtype]
        self.scaler = GradScaler('cuda') if args.amp_dtype == 'fp16' and device.type == 'cuda' else None

        if args.compile and hasattr(torch, 'compile'):
            if self.rank == 0:
                print(" [torch.compile] enabling...")
            self.model = torch.compile(self.model, dynamic=True, fullgraph=False)

        self.grad_clip = args.grad_clip

        # 预计算 region_idx 边界 buffer
        if len(self.interfaces_x) > 0:
            self.bx = torch.tensor(self.interfaces_x, dtype=torch.float32, device=device)
        else:
            self.bx = torch.empty(0, device=device)

        if len(self.interfaces_y) > 0:
            self.by = torch.tensor(self.interfaces_y, dtype=torch.float32, device=device)
        else:
            self.by = torch.empty(0, device=device)

        # 规则网格参数（用于瑞利商积分）
        self.nx_grid = 50
        self.ny_grid = 50
        self.x_grid = torch.linspace(0, self.x_end, self.nx_grid, device=device)
        self.y_grid = torch.linspace(0, self.y_end, self.ny_grid, device=device)

        if self.rank == 0:
            print(f"\n [INIT] Inverse problem setup complete.")
            print(f"        Target regions: {self.infer_regions}")
            print(f"        keff (used) = {self.keff_ref:.6f}; true = {self.keff_true:.6f}")
            print(f"        Initial guesses = {self.nu_sigma_f_unknown.detach().cpu().tolist()}")
            if not self.is_hard:
                print(f"        Rayleigh k_eff constraint ENABLED (w_keff={args.w_keff})")

        self.history = []

    def _get_nu_sigma_f(self, region_idx=None):
        vec = self.nu_sigma_f_base.clone().index_copy(
            0, self.infer_regions_tensor, self.nu_sigma_f_unknown)
        if region_idx is not None:
            return vec[region_idx]
        return vec

    def region_idx(self, x, y):
        if self.bx.numel() > 0:
            idx_x = torch.searchsorted(self.bx, x, side='left')
        else:
            idx_x = torch.zeros_like(x, dtype=torch.long)
        if self.by.numel() > 0:
            idx_y = torch.searchsorted(self.by, y, side='left')
        else:
            idx_y = torch.zeros_like(y, dtype=torch.long)
        return idx_x * self.n_regions_y + idx_y

    def sample_interior(self):
        n_total = self.args.n_interior
        n_local = get_local_chunk_size(n_total, self.rank, self.world_size)
        n_bc = int(n_total * self.args.boundary_sample_ratio)
        n_bc_local = get_local_chunk_size(n_bc, self.rank, self.world_size)
        n_if = int(n_total * self.args.interface_sample_ratio)
        n_if_local = get_local_chunk_size(n_if, self.rank, self.world_size)
        n_uni_local = max(n_local - n_bc_local - n_if_local, 1)

        x_uni = torch.rand(n_uni_local, device=device) * self.x_end
        y_uni = torch.rand(n_uni_local, device=device) * self.y_end

        strip = min(3.0 * self.args.delta, 0.3 * min(self.x_end, self.y_end))
        x_bc_list, y_bc_list = [], []
        if self.args.bc_left == 'V':
            n = n_bc_local // 4 if self.args.bc_right == 'V' else n_bc_local // 2
            x_bc_list.append(torch.rand(n, device=device) * strip)
            y_bc_list.append(torch.rand(n, device=device) * self.y_end)
        if self.args.bc_right == 'V':
            n = n_bc_local // 4 if self.args.bc_left == 'V' else n_bc_local // 2
            x_bc_list.append(self.x_end - torch.rand(n, device=device) * strip)
            y_bc_list.append(torch.rand(n, device=device) * self.y_end)
        if self.args.bc_bottom == 'V':
            n = n_bc_local // 4 if self.args.bc_top == 'V' else n_bc_local // 2
            x_bc_list.append(torch.rand(n, device=device) * self.x_end)
            y_bc_list.append(torch.rand(n, device=device) * strip)
        if self.args.bc_top == 'V':
            n = n_bc_local // 4 if self.args.bc_bottom == 'V' else n_bc_local // 2
            x_bc_list.append(torch.rand(n, device=device) * self.x_end)
            y_bc_list.append(self.y_end - torch.rand(n, device=device) * strip)

        x_bc = torch.cat(x_bc_list) if x_bc_list else torch.empty(0, device=device)
        y_bc = torch.cat(y_bc_list) if y_bc_list else torch.empty(0, device=device)

        x_if_list, y_if_list = [], []
        n_per = max(n_if_local // max(len(self.interfaces_x) + len(self.interfaces_y), 1), 1)
        strip_if = self.args.delta * 3
        for xi in self.interfaces_x:
            nh = n_per // 2
            x_if_list.append(xi - torch.rand(nh, device=device) * strip_if)
            x_if_list.append(xi + torch.rand(n_per - nh, device=device) * strip_if)
            y_if_list.append(torch.rand(n_per, device=device) * self.y_end)
        for yi in self.interfaces_y:
            nh = n_per // 2
            y_if_list.append(yi - torch.rand(nh, device=device) * strip_if)
            y_if_list.append(yi + torch.rand(n_per - nh, device=device) * strip_if)
            x_if_list.append(torch.rand(n_per, device=device) * self.x_end)

        x_if = torch.cat(x_if_list) if x_if_list else torch.empty(0, device=device)
        y_if = torch.cat(y_if_list) if y_if_list else torch.empty(0, device=device)

        x = torch.cat([x_uni, x_bc, x_if])
        y = torch.cat([y_uni, y_bc, y_if])
        perm = torch.randperm(x.shape[0], device=device)
        x = x[perm]
        y = y[perm]
        return x, y

    # ============================================================
    # PDE Loss
    # ============================================================
    def compute_pde_loss(self, x, y, chunk_size=500):
        N_pts = x.shape[0]
        n_ang = self.n_angles
        nu_sigma_f_vec = self._get_nu_sigma_f()

        with torch.no_grad():
            x_exp = x.repeat_interleave(n_ang)
            y_exp = y.repeat_interleave(n_ang)
            rid_all_full = self.region_idx(x_exp, y_exp)
            region_total_count = [(rid_all_full == r).sum().item() for r in range(self.n_regions)]

        loss_pde = torch.tensor(0.0, device=device)

        for i in range(0, N_pts, chunk_size):
            x_chunk = x[i:i + chunk_size]
            y_chunk = y[i:i + chunk_size]
            n_c = x_chunk.shape[0]

            x_all = x_chunk.repeat_interleave(n_ang).requires_grad_(True)
            y_all = y_chunk.repeat_interleave(n_ang).requires_grad_(True)
            mu_x_all = self.mu_x.repeat(n_c)
            mu_y_all = self.mu_y.repeat(n_c)

            psi_all = self.model(x_all, y_all, mu_x_all, mu_y_all)
            psi_mat = psi_all.reshape(n_c, n_ang)
            phi_chunk = torch.sum(psi_mat * self.w.unsqueeze(0), dim=1)

            grads = torch.autograd.grad(
                psi_all, [x_all, y_all],
                grad_outputs=torch.ones_like(psi_all),
                create_graph=True
            )
            dpsi_dx, dpsi_dy = grads[0], grads[1]

            stream = mu_x_all * dpsi_dx + mu_y_all * dpsi_dy
            rid_all = self.region_idx(x_all, y_all)
            phi_all = phi_chunk.repeat_interleave(n_ang)

            scatter_source = self.sigma_s[rid_all] * phi_all / (2.0 * np.pi)
            fission_source = nu_sigma_f_vec[rid_all] * phi_all / (2.0 * np.pi * self.keff_ref)
            absorption = self.sigma_t[rid_all] * psi_all

            residual = stream + absorption - scatter_source - fission_source

            for r in range(self.n_regions):
                mask_r = (rid_all == r)
                if mask_r.any() and region_total_count[r] > 0:
                    sq_sum = (residual[mask_r] ** 2).sum()
                    loss_pde = loss_pde + sq_sum / region_total_count[r]

        return loss_pde

    # ============================================================
    # 边界净泄漏计算（供瑞利商使用）
    # ============================================================
    def compute_leakage(self):
        n_leak = self.args.n_leak_sample
        n_ang = self.n_angles
        leak = torch.tensor(0.0, device=device)

        # 右边界 x=x_end, n=(1,0),  Omega·n = mu_x
        y_bc = torch.rand(n_leak, device=device) * self.y_end
        x_bc = torch.full((n_leak,), self.x_end, device=device)
        x_rep = x_bc.repeat_interleave(n_ang)
        y_rep = y_bc.repeat_interleave(n_ang)
        mu_x_rep = self.mu_x.repeat(n_leak)
        mu_y_rep = self.mu_y.repeat(n_leak)
        psi = self.model(x_rep, y_rep, mu_x_rep, mu_y_rep)
        leak += torch.sum(self.w.repeat(n_leak) * mu_x_rep * psi) * (self.y_end / n_leak)

        # 左边界 x=0, n=(-1,0), Omega·n = -mu_x
        y_bc = torch.rand(n_leak, device=device) * self.y_end
        x_bc = torch.zeros(n_leak, device=device)
        x_rep = x_bc.repeat_interleave(n_ang)
        y_rep = y_bc.repeat_interleave(n_ang)
        mu_x_rep = self.mu_x.repeat(n_leak)
        mu_y_rep = self.mu_y.repeat(n_leak)
        psi = self.model(x_rep, y_rep, mu_x_rep, mu_y_rep)
        leak += torch.sum(self.w.repeat(n_leak) * (-mu_x_rep) * psi) * (self.y_end / n_leak)

        # 上边界 y=y_end, n=(0,1), Omega·n = mu_y
        x_bc = torch.rand(n_leak, device=device) * self.x_end
        y_bc = torch.full((n_leak,), self.y_end, device=device)
        x_rep = x_bc.repeat_interleave(n_ang)
        y_rep = y_bc.repeat_interleave(n_ang)
        mu_x_rep = self.mu_x.repeat(n_leak)
        mu_y_rep = self.mu_y.repeat(n_leak)
        psi = self.model(x_rep, y_rep, mu_x_rep, mu_y_rep)
        leak += torch.sum(self.w.repeat(n_leak) * mu_y_rep * psi) * (self.x_end / n_leak)

        # 下边界 y=0, n=(0,-1), Omega·n = -mu_y
        x_bc = torch.rand(n_leak, device=device) * self.x_end
        y_bc = torch.zeros(n_leak, device=device)
        x_rep = x_bc.repeat_interleave(n_ang)
        y_rep = y_bc.repeat_interleave(n_ang)
        mu_x_rep = self.mu_x.repeat(n_leak)
        mu_y_rep = self.mu_y.repeat(n_leak)
        psi = self.model(x_rep, y_rep, mu_x_rep, mu_y_rep)
        leak += torch.sum(self.w.repeat(n_leak) * (-mu_y_rep) * psi) * (self.x_end / n_leak)

        return leak

    # ============================================================
    # 【修改】瑞利商 k_eff 损失：规则网格 + 二维梯形积分
    # ============================================================
    def compute_rayleigh_keff_loss(self):
        """
        计算瑞利商 k_eff 与参考 k_eff_ref 的 MSE loss。
        采用 200x200 规则网格 + 二维梯形积分，保留绝对幅度约束。
        """
        if not self.ref_data:
            return torch.tensor(0.0, device=device)

        nx, ny = self.nx_grid, self.ny_grid
        x_eval = torch.linspace(0, self.x_end, nx, device=device)
        y_eval = torch.linspace(0, self.y_end, ny, device=device)
        X, Y = torch.meshgrid(x_eval, y_eval, indexing='ij')
        x_flat = X.reshape(-1)
        y_flat = Y.reshape(-1)
        dx = self.x_end / (nx - 1)
        dy = self.y_end / (ny - 1)
        dV = dx * dy

        # 二维梯形积分权重
        wx = torch.ones(nx, device=device)
        wx[0] = 0.5
        wx[-1] = 0.5
        wy = torch.ones(ny, device=device)
        wy[0] = 0.5
        wy[-1] = 0.5
        W_trapz = torch.outer(wx, wy)

        # 计算标量通量（保留梯度，供反传使用）
        n_pts = x_flat.shape[0]
        n_ang = self.n_eval_angles
        chunk = 10000
        phi_all = torch.empty(n_pts, device=device, dtype=torch.float32)
        for i in range(0, n_pts, chunk):
            x_c = x_flat[i:i + chunk]
            y_c = y_flat[i:i + chunk]
            n_c = x_c.shape[0]
            x_rep = x_c.repeat_interleave(n_ang)
            y_rep = y_c.repeat_interleave(n_ang)
            mu_x_rep = self.mu_eval_x.repeat(n_c)
            mu_y_rep = self.mu_eval_y.repeat(n_c)
            psi = self.model(x_rep, y_rep, mu_x_rep, mu_y_rep)
            psi_mat = psi.reshape(n_c, n_ang)
            phi_all[i:i + chunk] = torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)

        phi_new = phi_all.reshape(nx, ny)
        phi_new_nonneg = torch.clamp(phi_new, min=0.0)

        rid = self.region_idx(x_flat, y_flat).reshape(nx, ny)
        nu_sigma_f_vec = self._get_nu_sigma_f()

        production = torch.sum(nu_sigma_f_vec[rid] * phi_new_nonneg * W_trapz) * dV
        absorption = torch.sum(self.sigma_a[rid] * phi_new_nonneg * W_trapz) * dV

        leak = self.compute_leakage()
        denominator = absorption + leak

        if denominator > 1e-12:
            k_rayleigh = production / denominator
            k_rayleigh = torch.clamp(k_rayleigh, min=0.1, max=5.0)
        else:
            k_rayleigh = torch.tensor(self.keff_ref, device=device)

        loss_keff = (k_rayleigh - self.keff_ref) ** 2
        return loss_keff

    def compute_measurement_loss(self):
        if self.x_meas is None:
            return torch.tensor(0.0, device=device)

        n_meas = len(self.x_meas)
        psi = self.model(self.x_meas_rep, self.y_meas_rep, self.mu_x_meas_rep, self.mu_y_meas_rep)
        psi_mat = psi.reshape(n_meas, self.n_eval_angles)
        phi_pred = torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)

        loss_meas = torch.mean((phi_pred - self.phi_meas) ** 2)
        return loss_meas

    def compute_bc_loss(self):
        if self.is_hard:
            return torch.tensor(0.0, device=device)
        bc_loss = torch.tensor(0.0, device=device)
        n_bc = self.args.n_bc_per_face
        n_ang = self.n_angles
        boundaries = [
            ('left', self.args.bc_left, torch.zeros(n_bc, device=device), torch.rand(n_bc, device=device) * self.y_end, 'x'),
            ('right', self.args.bc_right, torch.full((n_bc,), self.x_end, device=device), torch.rand(n_bc, device=device) * self.y_end, 'x'),
            ('bottom', self.args.bc_bottom, torch.rand(n_bc, device=device) * self.x_end, torch.zeros(n_bc, device=device), 'y'),
            ('top', self.args.bc_top, torch.rand(n_bc, device=device) * self.x_end, torch.full((n_bc,), self.y_end, device=device), 'y'),
        ]
        for name, bc_type, x_s, y_s, reflect_axis in boundaries:
            if bc_type == 'V':
                x_rep = x_s.repeat_interleave(n_ang)
                y_rep = y_s.repeat_interleave(n_ang)
                mu_x_rep = self.mu_x.repeat(n_bc)
                mu_y_rep = self.mu_y.repeat(n_bc)
                psi = self.model(x_rep, y_rep, mu_x_rep, mu_y_rep)
                if name == 'left':
                    mask_in = mu_x_rep > 0
                elif name == 'right':
                    mask_in = mu_x_rep < 0
                elif name == 'bottom':
                    mask_in = mu_y_rep > 0
                else:
                    mask_in = mu_y_rep < 0
                if mask_in.any():
                    bc_loss = bc_loss + (psi[mask_in] ** 2).mean()
            elif bc_type == 'R':
                x_rep = x_s.repeat_interleave(n_ang)
                y_rep = y_s.repeat_interleave(n_ang)
                mu_x_base = self.mu_x.repeat(n_bc)
                mu_y_base = self.mu_y.repeat(n_bc)
                if reflect_axis == 'x':
                    mu_x_mirror = -mu_x_base; mu_y_mirror = mu_y_base
                else:
                    mu_x_mirror = mu_x_base; mu_y_mirror = -mu_y_base
                x_cat = torch.cat([x_rep, x_rep])
                y_cat = torch.cat([y_rep, y_rep])
                mu_x_cat = torch.cat([mu_x_base, mu_x_mirror])
                mu_y_cat = torch.cat([mu_y_base, mu_y_mirror])
                psi_cat = self.model(x_cat, y_cat, mu_x_cat, mu_y_cat)
                psi = psi_cat[:len(x_rep)]
                psi_mirror = psi_cat[len(x_rep):]
                bc_loss = bc_loss + ((psi - psi_mirror) ** 2).mean()
        return bc_loss

    def compute_interface_loss(self):
        if self.is_hard:
            return torch.tensor(0.0, device=device)
        loss_if = torch.tensor(0.0, device=device)
        n_sample = self.args.n_bc_per_face
        n_ang = self.n_angles
        for xi in self.interfaces_x:
            x_if = torch.full((n_sample,), xi, device=device, requires_grad=True)
            y_if = torch.rand(n_sample, device=device) * self.y_end
            x_rep = x_if.repeat_interleave(n_ang)
            y_rep = y_if.repeat_interleave(n_ang)
            mu_x_rep = self.mu_x.repeat(n_sample)
            mu_y_rep = self.mu_y.repeat(n_sample)
            psi_left = self.model(x_rep - 1e-6, y_rep, mu_x_rep, mu_y_rep)
            psi_right = self.model(x_rep + 1e-6, y_rep, mu_x_rep, mu_y_rep)
            loss_psi = ((psi_left - psi_right) ** 2).mean()
            loss_if += loss_psi
            phi_left = torch.sum(psi_left.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            phi_right = torch.sum(psi_right.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            loss_phi = ((phi_left - phi_right) ** 2).mean()
            loss_if += 0.1 * loss_phi

        for yi in self.interfaces_y:
            x_if = torch.rand(n_sample, device=device) * self.x_end
            y_if = torch.full((n_sample,), yi, device=device, requires_grad=True)
            x_rep = x_if.repeat_interleave(n_ang)
            y_rep = y_if.repeat_interleave(n_ang)
            mu_x_rep = self.mu_x.repeat(n_sample)
            mu_y_rep = self.mu_y.repeat(n_sample)
            psi_bot = self.model(x_rep, y_rep - 1e-6, mu_x_rep, mu_y_rep)
            psi_top = self.model(x_rep, y_rep + 1e-6, mu_x_rep, mu_y_rep)
            loss_psi = ((psi_bot - psi_top) ** 2).mean()
            loss_if += loss_psi
            phi_bot = torch.sum(psi_bot.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            phi_top = torch.sum(psi_top.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            loss_phi = ((phi_bot - phi_top) ** 2).mean()
            loss_if += 0.1 * loss_phi
        return loss_if

    def evaluate_scalar_flux(self, x, y):
        N_pts = x.shape[0]
        n_ang = self.n_eval_angles
        chunk = 2000
        phi_all = torch.empty(N_pts, device=device, dtype=torch.float32)
        with torch.no_grad():
            for i in range(0, N_pts, chunk):
                x_c = x[i:i + chunk]
                y_c = y[i:i + chunk]
                n_c = x_c.shape[0]
                x_rep = x_c.repeat_interleave(n_ang)
                y_rep = y_c.repeat_interleave(n_ang)
                mu_x_rep = self.mu_eval_x.repeat(n_c)
                mu_y_rep = self.mu_eval_y.repeat(n_c)
                psi = self.model(x_rep, y_rep, mu_x_rep, mu_y_rep)
                psi_mat = psi.reshape(n_c, n_ang)
                phi_all[i:i + chunk] = torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)
        return phi_all

    def objective_landscape(self, save_dir, relative_radius=0.05, grid_size=5):
        """Profile the training objective near fitted physical parameters.

        Network weights and PDE points are fixed. Common random numbers make the
        leakage quadrature identical across grid points. The resulting curvature
        is a local fixed-network diagnostic, not a posterior covariance, an
        adjoint sensor Jacobian, or evidence of global identifiability.
        """
        import itertools
        n_params = len(self.infer_regions)
        if n_params not in (1, 2) or grid_size < 3 or grid_size % 2 == 0:
            raise ValueError('Objective landscape supports one/two parameters and an odd grid >= 3')
        original = self.nu_sigma_f_unknown.detach().clone()
        truth = torch.tensor(self.args.nu_sigma_f, device=device)[self.infer_regions_tensor]
        fractions = np.linspace(-relative_radius, relative_radius, grid_size)
        x_fixed, y_fixed = self.sample_interior()
        measurement = self.compute_measurement_loss()
        bc = self.compute_bc_loss()
        interface = self.compute_interface_loss()
        constant = self.args.w_meas * measurement + self.args.w_bc * bc + self.args.w_if * interface
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
        records = []
        try:
            for point in itertools.product(fractions, repeat=n_params):
                with torch.no_grad():
                    self.nu_sigma_f_unknown.copy_(original + truth * torch.tensor(
                        point, dtype=torch.float32, device=device))
                # Common random numbers for every leakage evaluation.
                torch.manual_seed(self.args.seed + 55501)
                if device.type == 'cuda':
                    torch.cuda.manual_seed_all(self.args.seed + 55501)
                pde = self.compute_pde_loss(x_fixed, y_fixed, self.args.pde_chunk_size)
                keff = self.compute_rayleigh_keff_loss()
                total = constant + self.args.w_pde * pde + self.args.w_keff * keff
                records.append((float(total.detach()), float(pde.detach()),
                                float(keff.detach()), float(measurement.detach())))
        finally:
            with torch.no_grad():
                self.nu_sigma_f_unknown.copy_(original)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
        if not torch.equal(self.nu_sigma_f_unknown.detach(), original):
            raise RuntimeError('Failed to restore inferred cross sections after objective profiling')

        shape = (grid_size,) * n_params
        values = np.asarray(records, dtype=np.float64)
        total = values[:, 0].reshape(shape)
        pde = values[:, 1].reshape(shape)
        keff = values[:, 2].reshape(shape)
        mid = grid_size // 2
        center = (mid,) * n_params
        # Finite differences use the actual grid spacing. With five points over
        # [-r, r], the spacing is r/2, not r.
        h = float(fractions[1] - fractions[0])
        hessian = np.zeros((n_params, n_params), dtype=np.float64)
        for j in range(n_params):
            plus = list(center); minus = list(center)
            plus[j] += 1; minus[j] -= 1
            hessian[j, j] = (total[tuple(plus)] - 2.0 * total[center] + total[tuple(minus)]) / h ** 2
        if n_params == 2:
            hessian[0, 1] = hessian[1, 0] = (
                total[mid + 1, mid + 1] - total[mid + 1, mid - 1]
                - total[mid - 1, mid + 1] + total[mid - 1, mid - 1]) / (4.0 * h ** 2)
        eigenvalues = np.linalg.eigvalsh(hessian)
        positive_definite = bool(np.all(eigenvalues > 0.0))
        condition = float(eigenvalues[-1] / eigenvalues[0]) if positive_definite else None
        coupling = None
        if n_params == 2 and hessian[0, 0] > 0.0 and hessian[1, 1] > 0.0:
            coupling = float(hessian[0, 1] / np.sqrt(hessian[0, 0] * hessian[1, 1]))
        np.savez(os.path.join(save_dir, 'objective_landscape.npz'),
                 fractional_coordinates=fractions, total_loss=total, pde_loss=pde,
                 keff_loss=keff, fitted_values=original.detach().cpu().numpy(),
                 truth_values=truth.detach().cpu().numpy(), infer_regions=np.asarray(self.infer_regions),
                 fractional_hessian=hessian, relative_radius=relative_radius,
                 fractional_step=h)
        return {
            'method': 'fixed_network_objective_profile_common_random_numbers',
            'relative_radius': relative_radius, 'fractional_step': h,
            'grid_size_per_parameter': grid_size,
            'scope': 'Local fixed-network curvature; not posterior uncertainty or global identifiability.',
            'infer_regions': list(self.infer_regions),
            'fractional_hessian': hessian.tolist(),
            'hessian_eigenvalues': eigenvalues.tolist(),
            'hessian_positive_definite': positive_definite,
            'hessian_condition_number': condition,
            'normalized_off_diagonal_curvature': coupling,
            'minimum_is_central': bool(np.unravel_index(np.argmin(total), shape) == center),
            'total_loss_range': [float(total.min()), float(total.max())],
        }

    # ============================================================
    # 纯 Epoch 训练（含瑞利商 k_eff 约束）
    # ============================================================
    def train(self, save_dir):
        if self.rank == 0:
            print(f"\n{'='*70}")
            print(f" 2D 4-Region INVERSE Problem | Regions: {self.n_regions}")
            print(f" BC mode: {self.args.bc_mode}")
            if self.args.angle_method == 'standard_sn':
                print(f" Angle: Standard SN S{4*self.args.sn_order} ({self.n_angles} angles, 2D plane)")
            else:
                print(f" Angle: Uniform ({self.n_angles} angles, 2D plane)")
            print(f" sigma_t model={self.sigma_t.detach().cpu().tolist()} | true={self.args.sigma_t}")
            print(f" sigma_s model={self.sigma_s.detach().cpu().tolist()} | true={self.args.sigma_s}")
            print(f" keff (fixed) = {self.keff_ref:.6f}")
            print(f" n_measurements = {len(self.x_meas)}")
            print(f" Epochs: {self.args.epochs}")
            print(f" AMP: Enabled | TF32: Enabled")
            if not self.is_hard:
                print(f" Rayleigh k_eff: w_keff={self.args.w_keff}")
            print(f"{'='*70}\n")

        start_epoch = self.resume_from_latest(save_dir) 


        for _ in range(start_epoch):
            self.scheduler.step()


        print(f"开始从{start_epoch}训练")

        for epoch in range(start_epoch,  self.args.epochs):
            self.optimizer.zero_grad()

            x, y = self.sample_interior()

            with autocast(device_type=device.type, dtype=self.amp_dtype,
                          enabled=self.amp_dtype is not None):
                loss_pde = self.compute_pde_loss(x, y, self.args.pde_chunk_size)
                loss_meas = self.compute_measurement_loss()
                loss_bc = self.compute_bc_loss()
                loss_if = self.compute_interface_loss()

                loss_keff = self.compute_rayleigh_keff_loss()

                if self.is_hard:
                    w_bc, w_if = 0.0, 0.0
                    #loss_keff = torch.tensor(0.0, device=device)
                else:
                    w_bc, w_if = self.args.w_bc, self.args.w_if
                


                loss_total = (self.args.w_pde * loss_pde
                              + self.args.w_meas * loss_meas
                              + w_bc * loss_bc
                              + w_if * loss_if
                              + self.args.w_keff * loss_keff)

            if self.scaler is not None:
                self.scaler.scale(loss_total).backward()
            else:
                loss_total.backward()

            if self.world_size > 1:
                for param in list(self.model.parameters()) + [self.nu_sigma_f_unknown]:
                    if param.grad is not None:
                        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                        param.grad /= self.world_size

            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(self.model.parameters()) + [self.nu_sigma_f_unknown], self.grad_clip
            )
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]['lr']

            loss_total_val = loss_total.item()
            hist = {
                'epoch': epoch,
                'loss_total': loss_total_val,
                'loss_pde': loss_pde.item(),
                'loss_meas': loss_meas.item(),
                'loss_bc': loss_bc.item() if isinstance(loss_bc, torch.Tensor) else loss_bc,
                'loss_if': loss_if.item() if isinstance(loss_if, torch.Tensor) else loss_if,
                'loss_keff': loss_keff.item(),
                'nu_sigma_f_0': self._get_nu_sigma_f()[0].item(),
                'nu_sigma_f_values': self.nu_sigma_f_unknown.detach().cpu().tolist(),
                'lr': current_lr
            }
            self.history.append(hist)

            if epoch % self.args.log_freq == 0 or epoch == self.args.epochs - 1:
                if self.rank == 0:
                    print(f" ep:{epoch:5d} | lr:{current_lr:.3e} | "
                          f"total:{hist['loss_total']:.3e} | pde:{hist['loss_pde']:.3e} | "
                          f"meas:{hist['loss_meas']:.3e} | bc:{hist['loss_bc']:.3e} | "
                          f"if:{hist['loss_if']:.3e} | keff:{hist['loss_keff']:.3e} | "
                          f"nu_sigma_f[0]={hist['nu_sigma_f_0']:.6f}")

            # 【修改】独立控制 plot_freq 与 save_freq，支持两者不同步
            do_plot = (epoch + 1) % self.args.plot_freq == 0 or epoch == self.args.epochs - 1
            do_save = (epoch + 1) % self.args.save_freq == 0 or epoch == self.args.epochs - 1

            if do_plot and self.rank == 0:
                self.plot_and_save(epoch, save_dir)

            if do_save and self.rank == 0:
                self.save_checkpoint(save_dir, epoch)
                self.save_history(save_dir)        # 新增：npz 与 ckpt 同步


        if self.rank == 0:
            print(f"\n{'='*70}")
            print(f" Inverse Training Completed.")
            print(f" Final inferred values = {self.nu_sigma_f_unknown.detach().cpu().tolist()}")
            print(f" True values = {[self.args.nu_sigma_f[r] for r in self.infer_regions]}")
            print(f"{'='*70}")

    # ============================================================
    # 【增强】plot_and_save：输出归一化 + 绝对通量 两组对比图
    # ============================================================
    def plot_and_save(self, epoch, save_dir):
        if self.rank != 0 or not self.ref_data:
            return
        
        with torch.no_grad():
            phi_pinn = self.evaluate_scalar_flux(self.ref_X_flat, self.ref_Y_flat).reshape(
                len(self.ref_x), len(self.ref_y))
            phi_openmc = self.ref_phi

            # ---------- 图1：归一化通量对比（形状对比） ----------
            phi_pinn_mean = phi_pinn.mean()
            phi_pinn_norm = phi_pinn / phi_pinn_mean if phi_pinn_mean > 1e-12 else phi_pinn
            phi_openmc_mean = phi_openmc.mean()
            phi_openmc_norm = phi_openmc / phi_openmc_mean if phi_openmc_mean > 1e-12 else phi_openmc

            rel_err_norm = torch.abs(phi_pinn_norm - phi_openmc_norm) / (phi_openmc_norm + 1e-12)

            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            im0 = axes[0].imshow(phi_pinn_norm.cpu().numpy().T, 
                                 extent=[0, self.x_end, 0, self.y_end], 
                                 origin='lower', cmap='viridis', aspect='auto')
            axes[0].set_title(f'PINN Normalized Flux\n($\\nu\\sigma_f$[0]={self._get_nu_sigma_f()[0].item():.4f})')
            axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
            fig.colorbar(im0, ax=axes[0], label='Normalized Flux')

            im1 = axes[1].imshow(phi_openmc_norm.cpu().numpy().T, 
                                 extent=[0, self.x_end, 0, self.y_end], 
                                 origin='lower', cmap='viridis', aspect='auto')
            axes[1].set_title(f'Reference Normalized Flux\n($k_{{eff}}$={self.keff_ref:.5f})')
            axes[1].set_xlabel('x'); axes[1].set_ylabel('y')
            fig.colorbar(im1, ax=axes[1], label='Normalized Flux')

            im2 = axes[2].imshow(rel_err_norm.cpu().numpy().T, 
                                 extent=[0, self.x_end, 0, self.y_end], 
                                 origin='lower', cmap='hot_r', vmax=0.5, aspect='auto')
            axes[2].set_title(f'Relative Error (Normalized)\n(Max={rel_err_norm.max().item():.4f})')
            axes[2].set_xlabel('x'); axes[2].set_ylabel('y')
            fig.colorbar(im2, ax=axes[2], label='Relative Error')
            
            plt.tight_layout()
            plot_path = os.path.join(save_dir, f"inverse_epoch_{epoch+1}_normalized.png")
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f" [PLOT] Saved normalized comparison: {plot_path}")

            # ---------- 图2：绝对通量对比（幅度约束验证） ----------
            abs_err = torch.abs(phi_pinn - phi_openmc)
            rel_err_abs = abs_err / (phi_openmc + 1e-12)

            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            im0 = axes[0].imshow(phi_pinn.cpu().numpy().T, 
                                 extent=[0, self.x_end, 0, self.y_end], 
                                 origin='lower', cmap='plasma', aspect='auto')
            axes[0].set_title(f'PINN Absolute Flux\n($\\nu\\sigma_f$[0]={self._get_nu_sigma_f()[0].item():.4f})')
            axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
            fig.colorbar(im0, ax=axes[0], label='Absolute Flux')

            im1 = axes[1].imshow(phi_openmc.cpu().numpy().T, 
                                 extent=[0, self.x_end, 0, self.y_end], 
                                 origin='lower', cmap='plasma', aspect='auto')
            axes[1].set_title(f'Reference Absolute Flux\n($k_{{eff}}$={self.keff_ref:.5f})')
            axes[1].set_xlabel('x'); axes[1].set_ylabel('y')
            fig.colorbar(im1, ax=axes[1], label='Absolute Flux')

            im2 = axes[2].imshow(rel_err_abs.cpu().numpy().T, 
                                 extent=[0, self.x_end, 0, self.y_end], 
                                 origin='lower', cmap='hot_r', vmax=0.5, aspect='auto')
            axes[2].set_title(f'Relative Error (Absolute)\n(Max={rel_err_abs.max().item():.4f})')
            axes[2].set_xlabel('x'); axes[2].set_ylabel('y')
            fig.colorbar(im2, ax=axes[2], label='Relative Error')
            
            plt.tight_layout()
            plot_path = os.path.join(save_dir, f"inverse_epoch_{epoch+1}_absolute.png")
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f" [PLOT] Saved absolute comparison: {plot_path}")

    def save_checkpoint(self, save_dir, epoch):
        if self.rank != 0:
            return
        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'nu_sigma_f_unknown': self.nu_sigma_f_unknown.detach().cpu().tolist(),
            'infer_regions': self.infer_regions,
            'history': self.history,
            'args': vars(self.args),
        }
        ckpt_path = os.path.join(save_dir, f"inverse_ckpt_epoch_{epoch+1}.pt")
        torch.save(ckpt, ckpt_path)
        print(f" [CKPT] Saved checkpoint to {ckpt_path}")

    def save_history(self, save_dir):
        if self.rank != 0:
            return
        os.makedirs(save_dir, exist_ok=True)
        np.savez(
            os.path.join(save_dir, "inverse_history.npz"),
            epoch=np.array([h['epoch'] for h in self.history]),
            loss_total=np.array([h['loss_total'] for h in self.history]),
            loss_pde=np.array([h['loss_pde'] for h in self.history]),
            loss_meas=np.array([h['loss_meas'] for h in self.history]),
            loss_bc=np.array([h['loss_bc'] for h in self.history]),
            loss_if=np.array([h['loss_if'] for h in self.history]),
            loss_keff=np.array([h['loss_keff'] for h in self.history]),
            nu_sigma_f_0=np.array([h['nu_sigma_f_0'] for h in self.history]),
            nu_sigma_f_values=np.array([h['nu_sigma_f_values'] for h in self.history]),
            infer_regions=np.array(self.infer_regions),
            lr=np.array([h['lr'] for h in self.history])
        )
        print(f" [HIST] History saved to {save_dir}")

    def verify_hard_constraints(self, n_check=5000):
        if not self.is_hard or self.rank != 0:
            return
        print("\n" + "=" * 70)
        print(" HARD CONSTRAINT VERIFICATION")
        print("=" * 70)
        eps = 1e-7
        with torch.no_grad():
            xi = self.interfaces_x[0] if self.interfaces_x else 0.0
            yi = self.interfaces_y[0] if self.interfaces_y else 0.0
            mu_x = self.mu_eval_x[:1].expand(n_check)
            mu_y = self.mu_eval_y[:1].expand(n_check)

            x_s = torch.rand(n_check, device=device) * xi
            y_s = torch.full((n_check,), yi, device=device)
            psi_0 = self.model(x_s, y_s - eps, mu_x, mu_y)
            psi_1 = self.model(x_s, y_s + eps, mu_x, mu_y)
            print(f" y={yi:.3f} (R0<->R1): max|delta_psi| = {(psi_0-psi_1).abs().max():.3e}")

            x_s = xi + torch.rand(n_check, device=device) * (self.x_end - xi)
            psi_2 = self.model(x_s, y_s - eps, mu_x, mu_y)
            psi_3 = self.model(x_s, y_s + eps, mu_x, mu_y)
            print(f" y={yi:.3f} (R2<->R3): max|delta_psi| = {(psi_2-psi_3).abs().max():.3e}")

            y_s = torch.rand(n_check, device=device) * yi
            x_s = torch.full((n_check,), xi, device=device)
            psi_0 = self.model(x_s - eps, y_s, mu_x, mu_y)
            psi_2 = self.model(x_s + eps, y_s, mu_x, mu_y)
            print(f" x={xi:.3f} (R0<->R2): max|delta_psi| = {(psi_0-psi_2).abs().max():.3e}")

            y_s = yi + torch.rand(n_check, device=device) * (self.y_end - yi)
            psi_1 = self.model(x_s - eps, y_s, mu_x, mu_y)
            psi_3 = self.model(x_s + eps, y_s, mu_x, mu_y)
            print(f" x={xi:.3f} (R1<->R3): max|delta_psi| = {(psi_1-psi_3).abs().max():.3e}")

            safe_y = torch.rand(n_check, device=device) * (self.y_end - 2*self.model.delta) + self.model.delta
            x_s = torch.full((n_check,), self.x_end, device=device)
            mask_in = self.mu_eval_x < 0
            if mask_in.any():
                mx = self.mu_eval_x[mask_in][:1].expand(n_check)
                my = self.mu_eval_y[mask_in][:1].expand(n_check)
                psi_v = self.model(x_s, safe_y, mx, my)
                print(f" BC Right (V, y in [d,1-d]): max|psi| = {psi_v.abs().max():.3e}")

            safe_x = torch.rand(n_check, device=device) * (self.x_end - 2*self.model.delta) + self.model.delta
            y_s = torch.full((n_check,), self.y_end, device=device)
            mask_in = self.mu_eval_y < 0
            if mask_in.any():
                mx = self.mu_eval_x[mask_in][:1].expand(n_check)
                my = self.mu_eval_y[mask_in][:1].expand(n_check)
                psi_v = self.model(safe_x, y_s, mx, my)
                print(f" BC Top (V, x in [d,1-d]): max|psi| = {psi_v.abs().max():.3e}")

            if self.args.bc_left == 'R':
                y_s = torch.rand(n_check, device=device) * self.y_end
                x_s = torch.zeros(n_check, device=device)
                mx_pos = self.mu_eval_x[:1].abs().expand(n_check)
                my_rand = self.mu_eval_y[:1].expand(n_check)
                psi_p = self.model(x_s, y_s, mx_pos, my_rand)
                psi_n = self.model(x_s, y_s, -mx_pos, my_rand)
                print(f" BC Left (R): max|delta_psi| = {(psi_p-psi_n).abs().max():.3e}")
            if self.args.bc_bottom == 'R':
                x_s = torch.rand(n_check, device=device) * self.x_end
                y_s = torch.zeros(n_check, device=device)
                mx_rand = self.mu_eval_x[:1].expand(n_check)
                my_pos = self.mu_eval_y[:1].abs().expand(n_check)
                psi_p = self.model(x_s, y_s, mx_rand, my_pos)
                psi_n = self.model(x_s, y_s, mx_rand, -my_pos)
                print(f" BC Bottom(R): max|delta_psi| = {(psi_p-psi_n).abs().max():.3e}")
        print("=" * 70 + "\n")


    def resume_from_latest(self, save_dir):
        """查找最新 inverse checkpoint 并恢复训练状态（含完整 history）。"""
        import glob, re
        ckpts = glob.glob(os.path.join(save_dir, "inverse_ckpt_epoch_*.pt"))
        if not ckpts:
            print(" [RESUME] No checkpoint found, start from scratch.")
            return 0
        latest = max(ckpts, key=lambda p: int(re.search(r'epoch_(\d+)', p).group(1)))
        ckpt = torch.load(latest, map_location=device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        with torch.no_grad():
            self.nu_sigma_f_unknown.copy_(torch.tensor(
                ckpt['nu_sigma_f_unknown'], dtype=torch.float32, device=device))
        self.history = ckpt['history']                     # 关键：历史完整接续
        start_epoch = ckpt['epoch'] + 1
        print(f" [RESUME] Loaded {latest}, resume from epoch {start_epoch}, "
              f"history length = {len(self.history)}")
        return start_epoch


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
    run_started = time.perf_counter()
    rank, local_rank, world_size = setup_distributed()
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')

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

    n_reg = (len(args.interfaces_x) + 1) * (len(args.interfaces_y) + 1)
    assert len(args.sigma_t) == n_reg
    assert len(args.sigma_s) == n_reg
    assert len(args.nu_sigma_f) == n_reg

    case_dir = os.path.join(args.save_dir, f"2d_inverse_{args.bc_mode}_seed{args.seed}_{args.vacuum_mode}_{args.run_tag}")
    os.makedirs(case_dir, exist_ok=True)
    if rank == 0:
        print(f"\n[SETUP] Case directory: {case_dir}")

    trainer = InverseTrainer2D(args, rank=rank, local_rank=local_rank, world_size=world_size)
    trainer.verify_hard_constraints(n_check=5000)
    trainer.train(case_dir)
    trainer.save_history(case_dir)

    if rank == 0:
        with torch.no_grad():
            nx, ny = 100, 100
            x_eval = torch.linspace(0, args.x_end, nx, device=device)
            y_eval = torch.linspace(0, args.y_end, ny, device=device)
            X, Y = torch.meshgrid(x_eval, y_eval, indexing='ij')
            x_flat = X.reshape(-1)
            y_flat = Y.reshape(-1)
            phi_eval = trainer.evaluate_scalar_flux(x_flat, y_flat).reshape(nx, ny)
            phi_eval = phi_eval / phi_eval.mean()
            np.savez(os.path.join(case_dir, args.output),
                     x=x_eval.cpu().numpy(), y=y_eval.cpu().numpy(),
                     scalar_flux=phi_eval.cpu().numpy(),
                     keff=trainer.keff_true, keff_used=trainer.keff_ref,
                     nu_sigma_f_inferred=trainer.nu_sigma_f_unknown.detach().cpu().numpy(),
                     nu_sigma_f_true=np.array(args.nu_sigma_f)[trainer.infer_regions],
                     infer_regions=np.array(trainer.infer_regions),
                     sensor_x=trainer.x_meas.cpu().numpy(), sensor_y=trainer.y_meas.cpu().numpy(),
                     sensor_phi_clean=trainer.phi_meas_clean.cpu().numpy(),
                     sensor_phi_noisy=trainer.phi_meas.cpu().numpy(),
                     interfaces_x=np.array(args.interfaces_x), interfaces_y=np.array(args.interfaces_y),
                     sigma_t=np.array(args.sigma_t), sigma_s=np.array(args.sigma_s),
                     sigma_t_model=trainer.sigma_t.detach().cpu().numpy(),
                     sigma_s_model=trainer.sigma_s.detach().cpu().numpy(),
                     nu_sigma_f=trainer._get_nu_sigma_f().detach().cpu().numpy())
            print(f"\n Final reference saved: {os.path.join(case_dir, args.output)}")

        with open(os.path.join(case_dir, "config.txt"), "w") as f:
            for k, v in sorted(vars(args).items()):
                f.write(f"{k}: {v}\n")
            f.write(f"\ncase_dir: {case_dir}\n")
            f.write(f"infer_regions: {trainer.infer_regions}\n")
            f.write(f"final_nu_sigma_f: {trainer.nu_sigma_f_unknown.detach().cpu().tolist()}\n")
            f.write(f"true_nu_sigma_f: {[args.nu_sigma_f[r] for r in trainer.infer_regions]}\n")
            f.write(f"keff_ref: {trainer.keff_true:.6f}; used: {trainer.keff_ref:.6f}\n")
        inferred = trainer.nu_sigma_f_unknown.detach().cpu().numpy()
        truth = np.array(args.nu_sigma_f)[trainer.infer_regions]
        with torch.no_grad():
            phi_ref_pred = trainer.evaluate_scalar_flux(
                trainer.ref_X_flat, trainer.ref_Y_flat).reshape(trainer.ref_phi.shape)
            phi_ref_pred = phi_ref_pred / phi_ref_pred.mean().clamp_min(1e-12)
            phi_ref_true = trainer.ref_phi / trainer.ref_phi.mean().clamp_min(1e-12)
            flux_relative_l2 = (torch.linalg.vector_norm(phi_ref_pred - phi_ref_true) /
                                torch.linalg.vector_norm(phi_ref_true)).item()
            measurement_rmse = float(np.sqrt(trainer.history[-1]['loss_meas']))
        landscape = trainer.objective_landscape(case_dir)
        run_record = {
            'args': vars(args), 'wall_seconds': time.perf_counter() - run_started,
            'infer_regions': trainer.infer_regions,
            'inferred': inferred.tolist(), 'truth': truth.tolist(),
            'absolute_error': np.abs(inferred - truth).tolist(),
            'relative_error': (np.abs(inferred - truth) / truth).tolist(),
            'normalized_flux_relative_l2': flux_relative_l2,
            'final_measurement_mse': trainer.history[-1]['loss_meas'],
            'final_measurement_rmse': measurement_rmse,
            'sensor_region_counts': trainer.sensor_region_counts,
            'sensor_target_fraction': trainer.sensor_target_fraction,
            'objective_landscape': landscape,
            'trainable_parameters': sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
            'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if torch.cuda.is_available() else 0.0,
            'gpu_name': torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'CPU',
        }
        with open(os.path.join(case_dir, 'run.json'), 'w', encoding='utf-8') as f:
            json.dump(run_record, f, indent=2)
        print("\n" + "=" * 70)
        print(f" 2D 4-Region INVERSE PINN Completed")
        print(f" Directory: {case_dir}")
        print(f" Final inferred = {trainer.nu_sigma_f_unknown.detach().cpu().tolist()}")
        print("=" * 70)

    if world_size > 1:
        dist.destroy_process_group()

def main():
    import sys
    if '--gpus' in sys.argv:
        idx = sys.argv.index('--gpus')
        if idx + 1 < len(sys.argv):
            gpus_str = sys.argv[idx + 1]
            os.environ['CUDA_VISIBLE_DEVICES'] = gpus_str

    parser = argparse.ArgumentParser(description='2D 4-Region PINN Inverse with Rayleigh k_eff constraint')
    # Geometry
    parser.add_argument('--x_end', type=float, default=1.0)
    parser.add_argument('--y_end', type=float, default=1.0)
    parser.add_argument('--interfaces_x', type=float, nargs='+', default=[0.5])
    parser.add_argument('--interfaces_y', type=float, nargs='+', default=[0.5])
    # Materials
    parser.add_argument('--sigma_t', type=float, nargs='+', default=[1.0, 0.8, 0.9, 0.7])
    parser.add_argument('--sigma_s', type=float, nargs='+', default=[0.7, 0.75, 0.65, 0.7])
    parser.add_argument('--nu_sigma_f', type=float, nargs='+', default=[0.8, 0.0, 0.7, 0.0])
    parser.add_argument('--infer_regions', type=int, nargs='+', default=[0])
    parser.add_argument('--nu_sigma_f_init', type=float, nargs='+', default=[0.5])
    # Boundary conditions
    parser.add_argument('--bc_left', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_right', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_bottom', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_top', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_mode', type=str, default='all_hard_buffer', choices=['all_hard_buffer', 'all_soft'])
    parser.add_argument('--vacuum_mode', type=str, default='char', choices=['ie', 'char'])


    # k_eff (fixed known)
    parser.add_argument('--keff_ref', type=float, default=0.0, help='Known k_eff from reference. If <=0, read from ref_path.')
    parser.add_argument('--keff_bias', type=float, default=0.0, help='Fractional bias applied to the known k_eff')
    parser.add_argument('--sigma_t_model_bias', type=float, default=0.0,
                        help='Fractional total-cross-section discrepancy between the inverse model and synthetic data')
    parser.add_argument('--sigma_s_model_bias', type=float, default=0.0,
                        help='Fractional scattering-cross-section discrepancy between the inverse model and synthetic data')
    # Network
    parser.add_argument('--delta', type=float, default=0.02)
    parser.add_argument('--fourier_dim', type=int, default=64)
    parser.add_argument('--n_hidden', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=4)
    parser.add_argument('--fourier_sigma', type=float, default=1.0)
    # Optimizer
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--grad_clip', type=float, default=10.0)
    # Sampling
    parser.add_argument('--n_interior', type=int, default=8000)
    parser.add_argument('--n_bc_per_face', type=int, default=500)
    parser.add_argument('--boundary_sample_ratio', type=float, default=0.15)
    parser.add_argument('--interface_sample_ratio', type=float, default=0.15)
    parser.add_argument('--pde_chunk_size', type=int, default=10000)
    # Angles
    parser.add_argument('--angle_method', type=str, default='standard_sn', choices=['standard_sn', 'uniform'])
    parser.add_argument('--sn_order', type=int, default=8)
    # Loss weights
    parser.add_argument('--w_pde', type=float, default=1.0, help='Weight for PDE residual loss')
    parser.add_argument('--w_meas', type=float, default=500.0, help='Weight for measurement fitting loss')
    parser.add_argument('--w_bc', type=float, default=200.0)
    parser.add_argument('--w_if', type=float, default=200.0)
    # 瑞利商 k_eff 损失权重
    parser.add_argument('--w_keff', type=float, default=10.0, help='Weight for Rayleigh quotient k_eff loss')
    parser.add_argument('--n_leak_sample', type=int, default=500, help='Boundary samples per face for leakage integral')
    # Training
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--amp_dtype', choices=['fp16', 'bf16', 'fp32'], default='bf16')
    parser.add_argument('--epochs', type=int, default=20000, help='Total training epochs')
    parser.add_argument('--log_freq', type=int, default=100)
    parser.add_argument('--save_freq', type=int, default=2000, help='Frequency to save .pt checkpoints')
    parser.add_argument('--plot_freq', type=int, default=2000, help='Frequency to plot flux comparison figures')
    # Measurements
    parser.add_argument('--n_measurements', type=int, default=256)
    parser.add_argument('--measurement_layout',
                        choices=['uniform', 'random', 'outside_target', 'outside_inferred', 'target_sparse'],
                        default='uniform')
    parser.add_argument('--target_sensor_fraction', type=float, default=0.1,
                        help='Fraction of measurements inside all inferred regions for target_sparse layout')
    parser.add_argument('--noise_level', type=float, default=0.0, help='Multiplicative Gaussian noise standard deviation')
    # I/O
    parser.add_argument('--ref_path', type=str, default='sn_2d_reference.npz')
    parser.add_argument('--output', type=str, default='inverse_output.npz')
    parser.add_argument('--save_dir', type=str, default='case2d_inverse_results')
    parser.add_argument('--run_tag', type=str, default='run')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--gpus', type=str, default=None)

    args = parser.parse_args()

    if 'RANK' not in os.environ:
        nprocs = torch.cuda.device_count() if torch.cuda.is_available() else 1
        mp.spawn(run_worker, args=(args,), nprocs=nprocs, join=True)
    else:
        _run_training(args)

if __name__ == '__main__':
    main()