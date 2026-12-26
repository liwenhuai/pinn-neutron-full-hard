#!/usr/bin/env python3
"""
inverse_3d_8region.py - 3D 八区域单群中子输运 PINN 反问题（反演 Region 0 的 nu_sigma_f）

【框架来源】inverse_2d_4region.py 的反问题逻辑：
  - 纯 epoch 训练（不做源迭代外循环），k_eff 固定为参考值 keff_ref（已知）；
  - nu_sigma_f[0] 作为 nn.Parameter 与网络参数联合训练；
  - PDE 残差中散射/裂变源使用"当前网络"的 phi（本征形式，keff_ref 固定）；
  - 损失 = w_pde*PDE + w_meas*测量点 + w_keff*瑞利商 keff + (软约束: w_bc*BC + w_if*IF)。

【工程体系来源】train_3d_8region.py v2（与正问题严格对齐）：
  - net3d_8region：Hard = 27 节点网络三线性插值 + IE 真空加性 + Hermite 反射；
                   Soft = 8 区域独立网络；
  - level_symmetric S_N 求积（默认，矩条件精确，运行时 assert 校验）；
  - PDE chunk 内即时 backward（每 chunk 释放计算图）、区域残差 scatter_add_
    聚合（每 chunk 0 次 GPU 同步）；
  - bf16 混合精度（torch.amp 新 API，fp16 回退 GradScaler）；
  - use_checkpoint 逐网梯度检查点（默认开启，支持 create_graph=True）。

【2026-08 多卡版】并行方案完全复用 train_3d_8region.py（正问题）：
  - mp.spawn 多进程（--gpus "0,1,2,3" 选卡；Windows 下 gloo / Linux 下 nccl）；
    无 RANK 环境变量时自动 spawn，亦兼容 torchrun 外部启动；
  - 不使用 DDP 包裹：每 rank 独立完整模型副本，
    梯度扁平化后单次 all_reduce（_flatten_dense_tensors 一次拷贝 + 一次通信
    + 一次回写，数学上与逐参数平均严格等价）；
    nu_sigma_f_0 的梯度并入同一扁平化通信（extra_params），一次归约完成；
  - GPU_MEM 显存加权采样划分（get_local_chunk_size，适配混合规格卡）；
  - 种子拆分：① 模型初始化各 rank 同种子（初始权重严格一致）；
              ② Trainer 构建后按 seed + rank 重设采样流（真数据并行）；
  - 通信顺序：全部 chunk + aux backward 完成 -> 一次扁平化 all_reduce
    -> unscale -> clip -> step（fp16 下平均与 unscale 均为线性操作，次序可交换）；
  - 损失日志跨 rank 平均；打印/绘图/存档仅 rank0 执行。

【瑞利商 k_eff 约束】规则网格（默认 20^3）+ 三维梯形积分：
  k_rayleigh = ∫ nu_sigma_f * phi dV / (∫ sigma_a * phi dV + Leak)
  保留计算图（梯度可流向网络与 nu_sigma_f_0），泄漏项为可微分边界积分。
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from contextlib import nullcontext
from torch.amp import autocast, GradScaler
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from scipy.special import roots_legendre
from net3d_8region import HardInterfaceNet3D, SoftInterfaceNet3D
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

device = None

# ============================================================
# 分布式辅助函数（与 train_3d_8region.py 完全一致）
# ============================================================
GPU_MEM = {0: 22, 1: 22, 2: 22, 3: 22}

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

def sync_grads_flat(model, world_size, extra_params=None):
    """【关键优化】梯度扁平化后单次 all_reduce（与正问题严格一致）。

    旧实现：for p in model.parameters(): dist.all_reduce(p.grad)
    27 个独立网络 => 数百个小张量通信，gloo/NCCL 下均被延迟主导，
    每 epoch 通信开销可达数十 ms 且 GPU 空转，是 CUDA 利用率低的主因。

    本实现：一次 _flatten_dense_tensors 拷贝 -> 一次 all_reduce -> 一次回写，
    数学上与逐参数平均严格等价。

    反问题扩展：extra_params（nu_sigma_f_0 等优化器内、模型外的参数）
    的梯度并入同一扁平化通信，一次归约完成。
    """
    if world_size == 1:
        return
    params = list(model.parameters())
    if extra_params is not None:
        params = params + list(extra_params)
    grads = []
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)  # 防止某 rank 未用到参数导致挂起
        grads.append(p.grad)
    flat_grads = _flatten_dense_tensors(grads)
    dist.all_reduce(flat_grads, op=dist.ReduceOp.SUM)
    flat_grads.div_(world_size)
    for p, g in zip(params, _unflatten_dense_tensors(flat_grads, grads)):
        p.grad.copy_(g)

# ============================================================
# 3D 角度离散（与 train_3d_8region.py 完全一致）
# ============================================================
def generate_standard_sn_angles_3d_np(n_azimuthal, n_polar):
    theta = np.linspace(0, 2 * np.pi, n_azimuthal, endpoint=False) + np.pi / n_azimuthal
    xi, w_xi = roots_legendre(n_polar)
    THETA, XI = np.meshgrid(theta, xi, indexing='ij')
    w_theta = 2 * np.pi / n_azimuthal
    W = np.outer(np.full(n_azimuthal, w_theta), w_xi)
    mu_z = XI
    sin_theta = np.sqrt(1.0 - XI ** 2)
    mu_x = sin_theta * np.cos(THETA)
    mu_y = sin_theta * np.sin(THETA)
    mu_x = mu_x.reshape(-1)
    mu_y = mu_y.reshape(-1)
    mu_z = mu_z.reshape(-1)
    w = W.reshape(-1)
    assert abs(w.sum() - 4 * np.pi) < 1e-10, f"Weight sum {w.sum()} != 4π"
    return mu_x, mu_y, mu_z, w

_LS_MU_TABLE = {
    2: [0.5773502691896258],
    4: [0.3500211985818058, 0.8688903007222013],
    6: [0.2666354015167047, 0.6815075988530931, 0.9261808765511314],
    8: [0.2182178902359924, 0.5773502691896258, 0.7867957924694431, 0.9511897312113418],
}

def generate_level_symmetric_3d_np(sn_order):
    import itertools
    if sn_order not in _LS_MU_TABLE:
        raise ValueError(f"level_symmetric 仅支持 N ∈ {sorted(_LS_MU_TABLE)}, 收到 {sn_order}")
    mu = np.array(_LS_MU_TABLE[sn_order], dtype=np.float64)
    L = sn_order // 2

    orbits = []
    for i in range(L):
        for j in range(i, L):
            k = (L - 1) - i - j
            if k >= j:
                orbits.append((i, j, k))

    dirs_per_orbit = []
    for (i, j, k) in orbits:
        pts = []
        for p in set(itertools.permutations([mu[i], mu[j], mu[k]])):
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        pts.append((sx * p[0], sy * p[1], sz * p[2]))
        dirs_per_orbit.append(np.array(pts, dtype=np.float64))

    n_orb = len(orbits)
    A = np.zeros((n_orb, n_orb), dtype=np.float64)
    ks = [0, 2, 3][:n_orb]
    for o, pts in enumerate(dirs_per_orbit):
        for r, k in enumerate(ks):
            A[r, o] = np.sum(pts[:, 0] ** (2 * k))
    b = np.array([4 * np.pi / (2 * k + 1) for k in ks])
    w_orb = np.linalg.solve(A, b)
    assert np.all(w_orb > 0), f"S{sn_order} 出现非正权重: {w_orb}"

    all_dirs = np.vstack(dirs_per_orbit)
    all_w = np.concatenate([np.full(d.shape[0], w_orb[o]) for o, d in enumerate(dirs_per_orbit)])
    n_expect = sn_order * (sn_order + 2)
    assert all_dirs.shape[0] == n_expect, f"S{sn_order} 方向数 {all_dirs.shape[0]} != {n_expect}"

    r = np.sqrt((all_dirs ** 2).sum(axis=1))
    assert np.allclose(r, 1.0, atol=1e-6), "方向未归一化"
    assert abs(all_w.sum() - 4 * np.pi) < 1e-8, f"Σw={all_w.sum()} != 4π"
    m2 = (all_w * all_dirs[:, 0] ** 2).sum()
    assert abs(m2 - 4 * np.pi / 3) < 1e-6, f"Σw·μx²={m2} != 4π/3"
    if n_orb >= 2:
        m4 = (all_w * all_dirs[:, 0] ** 4).sum()
        assert abs(m4 - 4 * np.pi / 5) < 1e-6, f"Σw·μx⁴={m4} != 4π/5"
    if n_orb >= 3:
        m6 = (all_w * all_dirs[:, 0] ** 6).sum()
        assert abs(m6 - 4 * np.pi / 7) < 1e-6, f"Σw·μx⁶={m6} != 4π/7"

    return (all_dirs[:, 0].astype(np.float64), all_dirs[:, 1].astype(np.float64),
            all_dirs[:, 2].astype(np.float64), all_w.astype(np.float64))

def generate_sn_angles_3d(sn_order, dev, angle_method='level_symmetric'):
    if angle_method == 'standard_sn':
        mu_x_np, mu_y_np, mu_z_np, w_np = generate_standard_sn_angles_3d_np(sn_order, sn_order)
    elif angle_method == 'level_symmetric':
        mu_x_np, mu_y_np, mu_z_np, w_np = generate_level_symmetric_3d_np(sn_order)
    else:
        raise ValueError(f"Unknown angle_method: {angle_method}")
    mu_x = torch.tensor(mu_x_np, device=dev, dtype=torch.float32)
    mu_y = torch.tensor(mu_y_np, device=dev, dtype=torch.float32)
    mu_z = torch.tensor(mu_z_np, device=dev, dtype=torch.float32)
    w = torch.tensor(w_np, device=dev, dtype=torch.float32)
    w_sum = w.sum().item()
    assert abs(w_sum - 4 * np.pi) < 1e-5, f"Weight sum {w_sum} != 4π"
    return mu_x, mu_y, mu_z, w


# ============================================================
# 3D 反问题 Trainer（nu_sigma_f[0] 与网络联合训练）
# ============================================================
class InverseTrainer3D:
    def __init__(self, args, rank=0, local_rank=0, world_size=1):
        self.args = args
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.x_end = args.x_end
        self.y_end = args.y_end
        self.z_end = args.z_end
        self.interfaces_x = sorted(args.interfaces_x)
        self.interfaces_y = sorted(args.interfaces_y)
        self.interfaces_z = sorted(args.interfaces_z)
        self.n_regions_x = len(self.interfaces_x) + 1
        self.n_regions_y = len(self.interfaces_y) + 1
        self.n_regions_z = len(self.interfaces_z) + 1
        self.n_regions = self.n_regions_x * self.n_regions_y * self.n_regions_z
        self.is_hard = (args.bc_mode == 'all_hard_buffer')

        # 固定材料参数（除 Region 0 的 nu_sigma_f 外）
        self.sigma_t = torch.tensor(args.sigma_t, dtype=torch.float32, device=device)
        self.sigma_s = torch.tensor(args.sigma_s, dtype=torch.float32, device=device)
        self.nu_sigma_f_base = torch.tensor(args.nu_sigma_f, dtype=torch.float32, device=device)
        self.nu_sigma_f_0 = nn.Parameter(
            torch.tensor(args.nu_sigma_f_init, dtype=torch.float32, device=device)
        )
        self.sigma_a = self.sigma_t - self.sigma_s

        # 3D 角度离散
        self.mu_x, self.mu_y, self.mu_z, self.w = generate_sn_angles_3d(
            args.sn_order, device, angle_method=args.angle_method
        )
        self.n_angles = len(self.mu_x)
        self.mu_eval_x, self.mu_eval_y, self.mu_eval_z, self.w_eval = \
            self.mu_x, self.mu_y, self.mu_z, self.w
        self.n_eval_angles = len(self.mu_eval_x)

        if self.rank == 0:
            print(f" [ANGLES] method={args.angle_method}, sn_order={args.sn_order}, "
                  f"n_angles={self.n_angles}, w_sum={self.w.sum().item():.6f} (4π={4*np.pi:.6f})")

        # ========== 加载参考数据 & 提取测量点 ==========
        self.ref_data = False
        self.keff_ref = args.keff_ref

        if not os.path.exists(args.ref_path):
            raise FileNotFoundError(f"Reference file {args.ref_path} not found.")

        if self.rank == 0:
            print(f"[REF] Loading reference data from {args.ref_path}")
        ref_npz = np.load(args.ref_path)
        self.ref_x = torch.tensor(ref_npz['x'], dtype=torch.float32, device=device)
        self.ref_y = torch.tensor(ref_npz['y'], dtype=torch.float32, device=device)
        self.ref_z = torch.tensor(ref_npz['z'], dtype=torch.float32, device=device)

        if 'scalar_flux' in ref_npz:
            ref_phi = torch.tensor(ref_npz['scalar_flux'], dtype=torch.float32, device=device)
        else:
            ref_phi = torch.tensor(ref_npz['phi'], dtype=torch.float32, device=device)

        # OpenMC 导出顺序为 (nz, ny, nx)；一维存储时按此顺序 reshape
        if ref_phi.dim() == 1:
            ref_phi = ref_phi.reshape(len(self.ref_z), len(self.ref_y), len(self.ref_x))

        if 'k_eff' in ref_npz and args.keff_ref <= 0:
            self.keff_ref = float(ref_npz['k_eff'])
        if self.rank == 0:
            print(f"[REF] Reference k_eff = {self.keff_ref:.6f}")



        # --- 测量点提取：均匀网格子采样（ref_phi 布局为 (nz, ny, nx)）---
        nx_ref, ny_ref, nz_ref = len(self.ref_x), len(self.ref_y), len(self.ref_z)
        n_side = max(int(round(args.n_measurements ** (1.0 / 3.0))), 2)
        n_meas = n_side ** 3

        ix = np.linspace(0, nx_ref - 1, n_side, dtype=int)
        iy = np.linspace(0, ny_ref - 1, n_side, dtype=int)
        iz = np.linspace(0, nz_ref - 1, n_side, dtype=int)
        ix_g, iy_g, iz_g = np.meshgrid(ix, iy, iz, indexing='ij')
        ix_f, iy_f, iz_f = ix_g.flatten(), iy_g.flatten(), iz_g.flatten()

        self.x_meas = self.ref_x[torch.tensor(ix_f, device=device)].clone()
        self.y_meas = self.ref_y[torch.tensor(iy_f, device=device)].clone()
        self.z_meas = self.ref_z[torch.tensor(iz_f, device=device)].clone()
        # ref_phi[iz, iy, ix]（存储顺序 nz, ny, nx）
        self.phi_meas = ref_phi[
            torch.tensor(iz_f, device=device),
            torch.tensor(iy_f, device=device),
            torch.tensor(ix_f, device=device)
        ].clone()

        # 可选：对测量值叠加高斯噪声（噪声敏感性研究）
        # 注：此处在各 rank 重设采样种子之前执行（初始化种子各 rank 一致），
        #     所有 rank 噪声序列与单卡版严格一致
        if args.meas_noise > 0:
            g = torch.Generator(device=device).manual_seed(args.seed + 777)
            noise = torch.randn(self.phi_meas.shape, generator=g, device=device)
            self.phi_meas = self.phi_meas * (1.0 + args.meas_noise * noise)
            if self.rank == 0:
                print(f"[MEAS] Added {args.meas_noise*100:.2f}% Gaussian noise to measurements.")

        if self.rank == 0:
            print(f"[MEAS] Extracted {n_meas} measurement points ({n_side}^3) from reference.")
            print(f"       phi_meas range: [{self.phi_meas.min():.4f}, {self.phi_meas.max():.4f}]")



        # 预计算测量扩展张量（点 × 角度）
        n_ang = self.n_eval_angles
        self.x_meas_rep = self.x_meas.repeat_interleave(n_ang)
        self.y_meas_rep = self.y_meas.repeat_interleave(n_ang)
        self.z_meas_rep = self.z_meas.repeat_interleave(n_ang)
        self.mu_x_meas_rep = self.mu_eval_x.repeat(n_meas)
        self.mu_y_meas_rep = self.mu_eval_y.repeat(n_meas)
        self.mu_z_meas_rep = self.mu_eval_z.repeat(n_meas)

        self.ref_phi = ref_phi  # (nz, ny, nx)
        X_ref, Y_ref, Z_ref = torch.meshgrid(self.ref_x, self.ref_y, self.ref_z, indexing='ij')
        self.ref_X_flat = X_ref.reshape(-1)
        self.ref_Y_flat = Y_ref.reshape(-1)
        self.ref_Z_flat = Z_ref.reshape(-1)
        ref_npz.close()
        self.ref_data = True

        # ========== 网络初始化（各 rank 同种子 -> 初始权重严格一致，无需广播）==========
        if self.is_hard:
            self.model = HardInterfaceNet3D(
                x_end=args.x_end, y_end=args.y_end, z_end=args.z_end,
                interfaces_x=args.interfaces_x, interfaces_y=args.interfaces_y,
                interfaces_z=args.interfaces_z,
                bc_left=args.bc_left, bc_right=args.bc_right,
                bc_bottom=args.bc_bottom, bc_top=args.bc_top,
                bc_front=args.bc_front, bc_back=args.bc_back,
                sigma_t=args.sigma_t, sigma_s=args.sigma_s, nu_sigma_f=args.nu_sigma_f,
                bc_mode='all_hard_buffer', delta=args.delta,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden,
                n_layers=args.n_layers, sigma=args.fourier_sigma,vacuum_mode=args.vacuum_mode,
                use_checkpoint=args.use_checkpoint
            ).to(device)
        else:
            self.model = SoftInterfaceNet3D(
                x_end=args.x_end, y_end=args.y_end, z_end=args.z_end,
                interfaces_x=args.interfaces_x, interfaces_y=args.interfaces_y,
                interfaces_z=args.interfaces_z,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden,
                n_layers=args.n_layers, sigma=args.fourier_sigma,
                use_checkpoint=args.use_checkpoint
            ).to(device)
        # 保留未编译模型引用（checkpoint 统一用 model_raw，避免 _orig_mod 前缀）
        self.model_raw = self.model

        # ========== 优化器（网络 + nu_sigma_f_0 联合）==========
        self.base_lr = args.lr
        self.all_params = list(self.model.parameters()) + [self.nu_sigma_f_0]
        self.optimizer = torch.optim.Adam(
            self.all_params, lr=args.lr, weight_decay=args.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=1.0, end_factor=0.1, total_iters=args.epochs
        )

        # ========== 混合精度（bf16 默认，与正问题一致）==========
        self.amp_dtype = None
        if torch.cuda.is_available() and args.amp_dtype != 'fp32':
            if args.amp_dtype == 'bf16':
                if torch.cuda.is_bf16_supported():
                    self.amp_dtype = torch.bfloat16
                else:
                    if self.rank == 0:
                        print(" [AMP] bf16 不受支持，回退到 fp16 + GradScaler")
                    self.amp_dtype = torch.float16
            else:
                self.amp_dtype = torch.float16
        self.scaler = GradScaler('cuda') if self.amp_dtype == torch.float16 else None

        if args.compile and hasattr(torch, 'compile'):
            if self.rank == 0:
                print(" [torch.compile] enabling...")
            self.model = torch.compile(self.model, dynamic=True, fullgraph=False)

        self.grad_clip = args.grad_clip

        # region_idx 边界 buffer
        self.bx = torch.tensor(self.interfaces_x, dtype=torch.float32, device=device) \
            if self.interfaces_x else torch.empty(0, device=device)
        self.by = torch.tensor(self.interfaces_y, dtype=torch.float32, device=device) \
            if self.interfaces_y else torch.empty(0, device=device)
        self.bz = torch.tensor(self.interfaces_z, dtype=torch.float32, device=device) \
            if self.interfaces_z else torch.empty(0, device=device)

        # 瑞利商积分规则网格（默认 20^3，三维显存/耗时权衡；可用 --rayleigh_grid 调整）
        self.n_ray = args.rayleigh_grid

        if self.rank == 0:
            print(f"\n [INIT] Inverse problem setup complete.")
            print(f"        Target: infer nu_sigma_f[0] (Region 0)")
            print(f"        keff (fixed) = {self.keff_ref:.6f}")
            print(f"        Initial guess nu_sigma_f[0] = {self.nu_sigma_f_0.item():.4f}")
            print(f"        True value   nu_sigma_f[0] = {args.nu_sigma_f[0]:.4f}")
            print(f"        Rayleigh grid = {self.n_ray}^3 | w_keff = {args.w_keff}")

        self.history = []

    def _amp_ctx(self):
        if self.amp_dtype is not None:
            return autocast('cuda', dtype=self.amp_dtype)
        return nullcontext()

    def _get_nu_sigma_f(self, region_idx=None):
        vec = torch.cat([
            self.nu_sigma_f_0.unsqueeze(0),
            self.nu_sigma_f_base[1:]
        ])
        if region_idx is not None:
            return vec[region_idx]
        return vec

    def region_idx(self, x, y, z):
        if self.bx.numel() > 0:
            idx_x = torch.searchsorted(self.bx, x, side='left')
        else:
            idx_x = torch.zeros_like(x, dtype=torch.long)
        if self.by.numel() > 0:
            idx_y = torch.searchsorted(self.by, y, side='left')
        else:
            idx_y = torch.zeros_like(y, dtype=torch.long)
        if self.bz.numel() > 0:
            idx_z = torch.searchsorted(self.bz, z, side='left')
        else:
            idx_z = torch.zeros_like(z, dtype=torch.long)
        return idx_x * self.n_regions_y * self.n_regions_z + idx_y * self.n_regions_z + idx_z

    def sample_interior(self):
        n_total = self.args.n_interior
        # 多卡：GPU_MEM 显存加权划分（与正问题 get_local_chunk_size 一致）
        n_local = get_local_chunk_size(n_total, self.rank, self.world_size)
        n_bc = int(n_total * self.args.boundary_sample_ratio)
        n_bc_local = get_local_chunk_size(n_bc, self.rank, self.world_size)
        n_if = int(n_total * self.args.interface_sample_ratio)
        n_if_local = get_local_chunk_size(n_if, self.rank, self.world_size)
        n_uni_local = max(n_local - n_bc_local - n_if_local, 1)

        x_uni = torch.rand(n_uni_local, device=device) * self.x_end
        y_uni = torch.rand(n_uni_local, device=device) * self.y_end
        z_uni = torch.rand(n_uni_local, device=device) * self.z_end

        strip = min(3.0 * self.args.delta, 0.3 * min(self.x_end, self.y_end, self.z_end))
        n_vac = sum([self.args.bc_left == 'V', self.args.bc_right == 'V',
                     self.args.bc_bottom == 'V', self.args.bc_top == 'V',
                     self.args.bc_front == 'V', self.args.bc_back == 'V'])
        n_vac = max(n_vac, 1)

        x_bc_list, y_bc_list, z_bc_list = [], [], []
        if self.args.bc_left == 'V':
            n = n_bc_local // n_vac
            x_bc_list.append(torch.rand(n, device=device) * strip)
            y_bc_list.append(torch.rand(n, device=device) * self.y_end)
            z_bc_list.append(torch.rand(n, device=device) * self.z_end)
        if self.args.bc_right == 'V':
            n = n_bc_local // n_vac
            x_bc_list.append(self.x_end - torch.rand(n, device=device) * strip)
            y_bc_list.append(torch.rand(n, device=device) * self.y_end)
            z_bc_list.append(torch.rand(n, device=device) * self.z_end)
        if self.args.bc_bottom == 'V':
            n = n_bc_local // n_vac
            x_bc_list.append(torch.rand(n, device=device) * self.x_end)
            y_bc_list.append(torch.rand(n, device=device) * strip)
            z_bc_list.append(torch.rand(n, device=device) * self.z_end)
        if self.args.bc_top == 'V':
            n = n_bc_local // n_vac
            x_bc_list.append(torch.rand(n, device=device) * self.x_end)
            y_bc_list.append(self.y_end - torch.rand(n, device=device) * strip)
            z_bc_list.append(torch.rand(n, device=device) * self.z_end)
        if self.args.bc_front == 'V':
            n = n_bc_local // n_vac
            x_bc_list.append(torch.rand(n, device=device) * self.x_end)
            y_bc_list.append(torch.rand(n, device=device) * self.y_end)
            z_bc_list.append(torch.rand(n, device=device) * strip)
        if self.args.bc_back == 'V':
            n = n_bc_local // n_vac
            x_bc_list.append(torch.rand(n, device=device) * self.x_end)
            y_bc_list.append(torch.rand(n, device=device) * self.y_end)
            z_bc_list.append(self.z_end - torch.rand(n, device=device) * strip)

        x_bc = torch.cat(x_bc_list) if x_bc_list else torch.empty(0, device=device)
        y_bc = torch.cat(y_bc_list) if y_bc_list else torch.empty(0, device=device)
        z_bc = torch.cat(z_bc_list) if z_bc_list else torch.empty(0, device=device)

        x_if_list, y_if_list, z_if_list = [], [], []
        n_if_total = max(len(self.interfaces_x) + len(self.interfaces_y) + len(self.interfaces_z), 1)
        n_per = max(n_if_local // n_if_total, 1)
        strip_if = self.args.delta * 3
        for xi in self.interfaces_x:
            nh = n_per // 2
            x_if_list.append(xi - torch.rand(nh, device=device) * strip_if)
            x_if_list.append(xi + torch.rand(n_per - nh, device=device) * strip_if)
            y_if_list.append(torch.rand(n_per, device=device) * self.y_end)
            z_if_list.append(torch.rand(n_per, device=device) * self.z_end)
        for yi in self.interfaces_y:
            nh = n_per // 2
            y_if_list.append(yi - torch.rand(nh, device=device) * strip_if)
            y_if_list.append(yi + torch.rand(n_per - nh, device=device) * strip_if)
            x_if_list.append(torch.rand(n_per, device=device) * self.x_end)
            z_if_list.append(torch.rand(n_per, device=device) * self.z_end)
        for zi in self.interfaces_z:
            nh = n_per // 2
            z_if_list.append(zi - torch.rand(nh, device=device) * strip_if)
            z_if_list.append(zi + torch.rand(n_per - nh, device=device) * strip_if)
            x_if_list.append(torch.rand(n_per, device=device) * self.x_end)
            y_if_list.append(torch.rand(n_per, device=device) * self.y_end)

        x_if = torch.cat(x_if_list) if x_if_list else torch.empty(0, device=device)
        y_if = torch.cat(y_if_list) if y_if_list else torch.empty(0, device=device)
        z_if = torch.cat(z_if_list) if z_if_list else torch.empty(0, device=device)

        x = torch.cat([x_uni, x_bc, x_if])
        y = torch.cat([y_uni, y_bc, y_if])
        z = torch.cat([z_uni, z_bc, z_if])
        perm = torch.randperm(x.shape[0], device=device)
        return x[perm], y[perm], z[perm]

    # ============================================================
    # PDE Loss（本征形式，keff_ref 固定；源项用当前网络 phi，梯度可流）
    # 每 chunk 内即时 backward，区域残差 scatter_add_ 聚合（0 次同步/chunk）
    # ============================================================
    def compute_pde_loss(self, x, y, z, chunk_size):
        N_pts = x.shape[0]
        n_ang = self.n_angles
        nu_sigma_f_vec = self._get_nu_sigma_f()

        with torch.no_grad():
            rid_pts = self.region_idx(x, y, z)
            region_denom = (torch.bincount(rid_pts, minlength=self.n_regions) * n_ang
                            ).clamp(min=1).to(torch.float32)

        phi_sum_t = torch.zeros((), device=device)
        loss_log_t = torch.zeros((), device=device)

        for i in range(0, N_pts, chunk_size):
            x_chunk = x[i:i + chunk_size]
            y_chunk = y[i:i + chunk_size]
            z_chunk = z[i:i + chunk_size]
            rid_chunk = rid_pts[i:i + chunk_size]
            n_c = x_chunk.shape[0]

            x_all = x_chunk.repeat_interleave(n_ang).requires_grad_(True)
            y_all = y_chunk.repeat_interleave(n_ang).requires_grad_(True)
            z_all = z_chunk.repeat_interleave(n_ang).requires_grad_(True)
            mu_x_all = self.mu_x.repeat(n_c)
            mu_y_all = self.mu_y.repeat(n_c)
            mu_z_all = self.mu_z.repeat(n_c)

            psi_all = self.model(x_all, y_all, z_all, mu_x_all, mu_y_all, mu_z_all)
            psi_mat = psi_all.reshape(n_c, n_ang)
            phi_chunk = torch.sum(psi_mat * self.w.unsqueeze(0), dim=1)
            phi_sum_t += phi_chunk.detach().sum()

            grads = torch.autograd.grad(
                psi_all, [x_all, y_all, z_all],
                grad_outputs=torch.ones_like(psi_all),
                create_graph=True
            )
            dpsi_dx, dpsi_dy, dpsi_dz = grads[0], grads[1], grads[2]

            stream = mu_x_all * dpsi_dx + mu_y_all * dpsi_dy + mu_z_all * dpsi_dz
            rid_all = rid_chunk.repeat_interleave(n_ang)
            # 本征形式：散射 + 裂变源均取当前 phi（keff_ref 固定）
            phi_all = phi_chunk.repeat_interleave(n_ang)

            scatter_source = self.sigma_s[rid_all] * phi_all / (4.0 * np.pi)
            fission_source = nu_sigma_f_vec[rid_all] * phi_all / (4.0 * np.pi * self.keff_ref)
            absorption = self.sigma_t[rid_all] * psi_all

            residual = stream + absorption - scatter_source - fission_source

            sq = torch.zeros(self.n_regions, device=device, dtype=torch.float32)
            sq.scatter_add_(0, rid_all, (residual ** 2).float())
            loss_pde_chunk = (sq / region_denom).sum()

            # 每个 chunk 立即 backward，释放该 chunk 计算图（梯度累加）
            if loss_pde_chunk.requires_grad:
                if self.scaler is not None:
                    self.scaler.scale(loss_pde_chunk).backward()
                else:
                    loss_pde_chunk.backward()

            loss_log_t += loss_pde_chunk.detach()

        loss_pde_total = loss_log_t.item()
        phi_mean_val = (phi_sum_t / max(N_pts, 1)).item()
        return loss_pde_total, phi_mean_val

    # ============================================================
    # 可微分边界净泄漏（供瑞利商使用；六面全部计入，符号 Ω·n）
    # ============================================================
    def compute_leakage_differentiable(self):
        n_leak = self.args.n_leak_sample
        n_ang = self.n_angles
        leak = torch.tensor(0.0, device=device)

        def _face_leak(x_s, y_s, z_s, sign, axis, area):
            x_rep = x_s.repeat_interleave(n_ang)
            y_rep = y_s.repeat_interleave(n_ang)
            z_rep = z_s.repeat_interleave(n_ang)
            mx = self.mu_x.repeat(n_leak)
            my = self.mu_y.repeat(n_leak)
            mz = self.mu_z.repeat(n_leak)
            psi = self.model(x_rep, y_rep, z_rep, mx, my, mz)
            if axis == 'x':
                mu_n = sign * mx
            elif axis == 'y':
                mu_n = sign * my
            else:
                mu_n = sign * mz
            return torch.sum(self.w.repeat(n_leak) * mu_n * psi) * (area / n_leak)

        # x = x_end (n=+x) / x = 0 (n=-x)
        y_s = torch.rand(n_leak, device=device) * self.y_end
        z_s = torch.rand(n_leak, device=device) * self.z_end
        leak = leak + _face_leak(torch.full((n_leak,), self.x_end, device=device),
                                 y_s, z_s, +1.0, 'x', self.y_end * self.z_end)
        leak = leak + _face_leak(torch.zeros(n_leak, device=device),
                                 y_s, z_s, -1.0, 'x', self.y_end * self.z_end)
        # y = y_end / y = 0
        x_s = torch.rand(n_leak, device=device) * self.x_end
        z_s = torch.rand(n_leak, device=device) * self.z_end
        leak = leak + _face_leak(x_s, torch.full((n_leak,), self.y_end, device=device),
                                 z_s, +1.0, 'y', self.x_end * self.z_end)
        leak = leak + _face_leak(x_s, torch.zeros(n_leak, device=device),
                                 z_s, -1.0, 'y', self.x_end * self.z_end)
        # z = z_end / z = 0
        x_s = torch.rand(n_leak, device=device) * self.x_end
        y_s = torch.rand(n_leak, device=device) * self.y_end
        leak = leak + _face_leak(x_s, y_s, torch.full((n_leak,), self.z_end, device=device),
                                 +1.0, 'z', self.x_end * self.y_end)
        leak = leak + _face_leak(x_s, y_s, torch.zeros(n_leak, device=device),
                                 -1.0, 'z', self.x_end * self.y_end)
        return leak

    # ============================================================
    # 瑞利商 k_eff 损失：规则网格 + 三维梯形积分（保留梯度）
    # ============================================================
    def compute_rayleigh_keff_loss(self):
        n = self.n_ray
        x_eval = torch.linspace(0, self.x_end, n, device=device)
        y_eval = torch.linspace(0, self.y_end, n, device=device)
        z_eval = torch.linspace(0, self.z_end, n, device=device)
        X, Y, Z = torch.meshgrid(x_eval, y_eval, z_eval, indexing='ij')
        x_flat = X.reshape(-1)
        y_flat = Y.reshape(-1)
        z_flat = Z.reshape(-1)
        dx = self.x_end / (n - 1)
        dy = self.y_end / (n - 1)
        dz = self.z_end / (n - 1)
        dV = dx * dy * dz

        wx = torch.ones(n, device=device); wx[0] = 0.5; wx[-1] = 0.5
        wy = torch.ones(n, device=device); wy[0] = 0.5; wy[-1] = 0.5
        wz = torch.ones(n, device=device); wz[0] = 0.5; wz[-1] = 0.5
        W_trapz = (wx[:, None, None] * wy[None, :, None] * wz[None, None, :]).reshape(-1)

        rid = self.region_idx(x_flat, y_flat, z_flat)
        nu_sigma_f_vec = self._get_nu_sigma_f()

        # 分 chunk 评估 phi（保留梯度），分块累加 P / A
        n_pts = x_flat.shape[0]
        n_ang = self.n_eval_angles
        chunk = self.args.rayleigh_chunk
        production = torch.tensor(0.0, device=device)
        absorption = torch.tensor(0.0, device=device)
        for i in range(0, n_pts, chunk):
            x_c = x_flat[i:i + chunk]
            y_c = y_flat[i:i + chunk]
            z_c = z_flat[i:i + chunk]
            n_c = x_c.shape[0]
            x_rep = x_c.repeat_interleave(n_ang)
            y_rep = y_c.repeat_interleave(n_ang)
            z_rep = z_c.repeat_interleave(n_ang)
            mx = self.mu_eval_x.repeat(n_c)
            my = self.mu_eval_y.repeat(n_c)
            mz = self.mu_eval_z.repeat(n_c)
            psi = self.model(x_rep, y_rep, z_rep, mx, my, mz)
            phi_c = torch.sum(psi.reshape(n_c, n_ang) * self.w_eval.unsqueeze(0), dim=1)
            phi_c = torch.clamp(phi_c, min=0.0)
            w_c = W_trapz[i:i + chunk]
            rid_c = rid[i:i + chunk]
            production = production + torch.sum(nu_sigma_f_vec[rid_c] * phi_c * w_c) * dV
            absorption = absorption + torch.sum(self.sigma_a[rid_c] * phi_c * w_c) * dV

        leak = self.compute_leakage_differentiable()
        denominator = absorption + leak

        k_rayleigh = torch.where(
            denominator > 1e-12,
            production / denominator.clamp(min=1e-12),
            torch.tensor(self.keff_ref, device=device)
        )
        k_rayleigh = torch.clamp(k_rayleigh, min=0.1, max=5.0)
        loss_keff = (k_rayleigh - self.keff_ref) ** 2
        return loss_keff, k_rayleigh.detach()

    def compute_measurement_loss(self):
        psi = self.model(self.x_meas_rep, self.y_meas_rep, self.z_meas_rep,
                         self.mu_x_meas_rep, self.mu_y_meas_rep, self.mu_z_meas_rep)
        psi_mat = psi.reshape(len(self.x_meas), self.n_eval_angles)
        phi_pred = torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)
        return torch.mean((phi_pred - self.phi_meas) ** 2)

    def compute_bc_loss(self):
        if self.is_hard:
            return torch.tensor(0.0, device=device)
        bc_loss = torch.tensor(0.0, device=device)
        n_bc = self.args.n_bc_per_face
        n_ang = self.n_angles
        boundaries = [
            ('left', self.args.bc_left, torch.zeros(n_bc, device=device),
             torch.rand(n_bc, device=device) * self.y_end, torch.rand(n_bc, device=device) * self.z_end, 'x'),
            ('right', self.args.bc_right, torch.full((n_bc,), self.x_end, device=device),
             torch.rand(n_bc, device=device) * self.y_end, torch.rand(n_bc, device=device) * self.z_end, 'x'),
            ('bottom', self.args.bc_bottom, torch.rand(n_bc, device=device) * self.x_end,
             torch.zeros(n_bc, device=device), torch.rand(n_bc, device=device) * self.z_end, 'y'),
            ('top', self.args.bc_top, torch.rand(n_bc, device=device) * self.x_end,
             torch.full((n_bc,), self.y_end, device=device), torch.rand(n_bc, device=device) * self.z_end, 'y'),
            ('front', self.args.bc_front, torch.rand(n_bc, device=device) * self.x_end,
             torch.rand(n_bc, device=device) * self.y_end, torch.zeros(n_bc, device=device), 'z'),
            ('back', self.args.bc_back, torch.rand(n_bc, device=device) * self.x_end,
             torch.rand(n_bc, device=device) * self.y_end, torch.full((n_bc,), self.z_end, device=device), 'z'),
        ]
        for name, bc_type, x_s, y_s, z_s, reflect_axis in boundaries:
            if bc_type == 'V':
                x_rep = x_s.repeat_interleave(n_ang)
                y_rep = y_s.repeat_interleave(n_ang)
                z_rep = z_s.repeat_interleave(n_ang)
                mx = self.mu_x.repeat(n_bc)
                my = self.mu_y.repeat(n_bc)
                mz = self.mu_z.repeat(n_bc)
                psi = self.model(x_rep, y_rep, z_rep, mx, my, mz)
                if name == 'left':
                    mask_in = mx > 0
                elif name == 'right':
                    mask_in = mx < 0
                elif name == 'bottom':
                    mask_in = my > 0
                elif name == 'top':
                    mask_in = my < 0
                elif name == 'front':
                    mask_in = mz > 0
                else:
                    mask_in = mz < 0
                if mask_in.any():
                    bc_loss = bc_loss + (psi[mask_in] ** 2).mean()
            elif bc_type == 'R':
                x_rep = x_s.repeat_interleave(n_ang)
                y_rep = y_s.repeat_interleave(n_ang)
                z_rep = z_s.repeat_interleave(n_ang)
                mx_b = self.mu_x.repeat(n_bc)
                my_b = self.mu_y.repeat(n_bc)
                mz_b = self.mu_z.repeat(n_bc)
                if reflect_axis == 'x':
                    mx_m, my_m, mz_m = -mx_b, my_b, mz_b
                elif reflect_axis == 'y':
                    mx_m, my_m, mz_m = mx_b, -my_b, mz_b
                else:
                    mx_m, my_m, mz_m = mx_b, my_b, -mz_b
                x_cat = torch.cat([x_rep, x_rep])
                y_cat = torch.cat([y_rep, y_rep])
                z_cat = torch.cat([z_rep, z_rep])
                mx_cat = torch.cat([mx_b, mx_m])
                my_cat = torch.cat([my_b, my_m])
                mz_cat = torch.cat([mz_b, mz_m])
                psi_cat = self.model(x_cat, y_cat, z_cat, mx_cat, my_cat, mz_cat)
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
        eps = 1e-6
        for axis, interfaces in (('x', self.interfaces_x),
                                 ('y', self.interfaces_y),
                                 ('z', self.interfaces_z)):
            for vi in interfaces:
                if axis == 'x':
                    p_a = (torch.full((n_sample,), vi - eps, device=device),
                           torch.rand(n_sample, device=device) * self.y_end,
                           torch.rand(n_sample, device=device) * self.z_end)
                    p_b = (torch.full((n_sample,), vi + eps, device=device),
                           p_a[1], p_a[2])
                elif axis == 'y':
                    p_a = (torch.rand(n_sample, device=device) * self.x_end,
                           torch.full((n_sample,), vi - eps, device=device),
                           torch.rand(n_sample, device=device) * self.z_end)
                    p_b = (p_a[0], torch.full((n_sample,), vi + eps, device=device), p_a[2])
                else:
                    p_a = (torch.rand(n_sample, device=device) * self.x_end,
                           torch.rand(n_sample, device=device) * self.y_end,
                           torch.full((n_sample,), vi - eps, device=device))
                    p_b = (p_a[0], p_a[1], torch.full((n_sample,), vi + eps, device=device))

                def _eval(p):
                    x_rep = p[0].repeat_interleave(n_ang)
                    y_rep = p[1].repeat_interleave(n_ang)
                    z_rep = p[2].repeat_interleave(n_ang)
                    mx = self.mu_x.repeat(n_sample)
                    my = self.mu_y.repeat(n_sample)
                    mz = self.mu_z.repeat(n_sample)
                    return self.model(x_rep, y_rep, z_rep, mx, my, mz)

                psi_a = _eval(p_a)
                psi_b = _eval(p_b)
                loss_if = loss_if + ((psi_a - psi_b) ** 2).mean()
                phi_a = torch.sum(psi_a.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
                phi_b = torch.sum(psi_b.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
                loss_if = loss_if + 0.1 * ((phi_a - phi_b) ** 2).mean()
        return loss_if

    def evaluate_scalar_flux(self, x, y, z):
        N_pts = x.shape[0]
        n_ang = self.n_eval_angles
        # 【修复】chunk 20000 -> 4000：单次前向 96万行->19万行，
        # 避免驱动层异步 CUDA 错误（illegal memory access / unknown error）
        chunk = min(N_pts, 1000)
        phi_all = torch.empty(N_pts, device=device, dtype=torch.float32)
        # no_grad 评估下梯度检查点无意义，临时关闭以减少 kernel 调度开销
        ckpt_flag = getattr(self.model_raw, 'use_checkpoint', None)
        if ckpt_flag is not None:
            self.model_raw.use_checkpoint = False
        try:
            with torch.no_grad():
                with self._amp_ctx():
                    for i in range(0, N_pts, chunk):
                        x_c = x[i:i + chunk]
                        y_c = y[i:i + chunk]
                        z_c = z[i:i + chunk]
                        n_c = x_c.shape[0]
                        psi = self.model(
                            x_c.repeat_interleave(n_ang),
                            y_c.repeat_interleave(n_ang),
                            z_c.repeat_interleave(n_ang),
                            self.mu_eval_x.repeat(n_c),
                            self.mu_eval_y.repeat(n_c),
                            self.mu_eval_z.repeat(n_c))
                        phi_all[i:i + chunk] = torch.sum(
                            psi.reshape(n_c, n_ang) * self.w_eval.unsqueeze(0), dim=1)
        finally:
            if ckpt_flag is not None:
                self.model_raw.use_checkpoint = ckpt_flag
        return phi_all

    # ============================================================
    # 纯 Epoch 训练（联合训练网络 + nu_sigma_f_0）
    # ============================================================
    def train(self, save_dir):
        if self.rank == 0:
            amp_str = {torch.bfloat16: 'bf16', torch.float16: 'fp16'}.get(self.amp_dtype, 'fp32')
            print(f"\n{'='*70}")
            print(f" 3D 8-Region INVERSE Problem | Regions: {self.n_regions}")
            print(f" BC mode: {self.args.bc_mode} | AMP: {amp_str} | world_size: {self.world_size}")
            print(f" Angle: {self.args.angle_method} ({self.n_angles} angles, full sphere)")
            print(f" sigma_t={self.args.sigma_t} | sigma_s={self.args.sigma_s}")
            print(f" keff (fixed) = {self.keff_ref:.6f} | n_measurements = {len(self.x_meas)}")
            print(f" Epochs: {self.args.epochs} | w_pde={self.args.w_pde} "
                  f"w_meas={self.args.w_meas} w_keff={self.args.w_keff}")
            if not self.is_hard:
                print(f" w_bc={self.args.w_bc} w_if={self.args.w_if}")
            print(f"{'='*70}\n")

        for epoch in range(self.args.epochs):
            t_epoch = time.perf_counter()
            self.optimizer.zero_grad()

            x, y, z = self.sample_interior()

            # ===== PDE loss：chunk 内即时 backward，返回标量 =====
            with self._amp_ctx():
                loss_pde_val, phi_mean_val = self.compute_pde_loss(
                    x, y, z, self.args.pde_chunk_size)

                # ===== 其余损失：统一累加后一次 backward =====
                loss_meas = self.compute_measurement_loss()
                loss_keff, k_rayleigh_val = self.compute_rayleigh_keff_loss()
                loss_bc = self.compute_bc_loss()
                loss_if = self.compute_interface_loss()

                if self.is_hard:
                    w_bc, w_if = 0.0, 0.0
                else:
                    w_bc, w_if = self.args.w_bc, self.args.w_if

                loss_aux = (self.args.w_meas * loss_meas
                            + self.args.w_keff * loss_keff
                            + w_bc * loss_bc
                            + w_if * loss_if)

            if loss_aux.requires_grad:
                if self.scaler is not None:
                    self.scaler.scale(loss_aux).backward()
                else:
                    loss_aux.backward()

            # ===== 【关键优化】数据并行：梯度扁平化后单次 all_reduce =====
            # 每 epoch 所有 chunk 与 aux loss 反传完成后，统一做一次扁平化通信。
            # fp16 下梯度为 scaled 梯度，平均与 unscale 均为线性操作，次序可交换。
            # nu_sigma_f_0（模型外参数）的梯度并入同一扁平化通信。
            sync_grads_flat(self.model, self.world_size, extra_params=[self.nu_sigma_f_0])

            # ===== 统一 unscale、梯度裁剪与参数更新（与正问题次序一致）=====
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.all_params, self.grad_clip)
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]['lr']
            dt_epoch = time.perf_counter() - t_epoch

            # 日志值（多卡：跨 rank 平均后由 rank0 打印，与正问题一致）
            loss_vals = torch.tensor([
                loss_pde_val,
                loss_meas.item(),
                loss_keff.item(),
                loss_bc.item() if isinstance(loss_bc, torch.Tensor) else loss_bc,
                loss_if.item() if isinstance(loss_if, torch.Tensor) else loss_if,
                phi_mean_val
            ], device=device)
            if self.world_size > 1:
                dist.all_reduce(loss_vals, op=dist.ReduceOp.SUM)
                loss_vals /= self.world_size
            (loss_pde_val, loss_meas_val, loss_keff_val,
             loss_bc_val, loss_if_val, phi_mean_val) = loss_vals.tolist()

            total_val = (self.args.w_pde * loss_pde_val + self.args.w_meas * loss_meas_val
                         + self.args.w_keff * loss_keff_val
                         + w_bc * loss_bc_val + w_if * loss_if_val)

            hist = {
                'epoch': epoch, 'loss_total': total_val, 'loss_pde': loss_pde_val,
                'loss_meas': loss_meas_val, 'loss_bc': loss_bc_val, 'loss_if': loss_if_val,
                'loss_keff': loss_keff_val, 'k_rayleigh': k_rayleigh_val.item(),
                'nu_sigma_f_0': self.nu_sigma_f_0.item(), 'lr': current_lr
            }
            self.history.append(hist)

            if epoch % self.args.log_freq == 0 or epoch == self.args.epochs - 1:
                if self.rank == 0:
                    print(f" ep:{epoch:5d} | lr:{current_lr:.3e} | "
                          f"total:{total_val:.3e} | pde:{loss_pde_val:.3e} | "
                          f"meas:{loss_meas_val:.3e} | bc:{loss_bc_val:.3e} | "
                          f"if:{loss_if_val:.3e} | keff:{loss_keff_val:.3e} | "
                          f"k_R={hist['k_rayleigh']:.5f} | "
                          f"nu_sigma_f[0]={hist['nu_sigma_f_0']:.6f} | "
                          f"phi_mean:{phi_mean_val:.4f} | {dt_epoch*1e3:.0f}ms")

            do_plot = (epoch + 1) % self.args.plot_freq == 0 or epoch == self.args.epochs - 1
            do_save = (epoch + 1) % self.args.save_freq == 0 or epoch == self.args.epochs - 1
            if do_plot and self.rank == 0:
                try:
                    self.plot_and_save(epoch, save_dir)
                except RuntimeError as e:
                    # 评估/绘图崩溃不应终止训练
                    print(f"\n [PLOT] plot_and_save failed at epoch {epoch}: {e}")
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.synchronize()
                        except RuntimeError:
                            pass
            if do_save and self.rank == 0:
                self.save_checkpoint(save_dir, epoch)

        if self.rank == 0:
            print(f"\n{'='*70}")
            print(f" Inverse Training Completed.")
            print(f" Final nu_sigma_f[0] = {self.nu_sigma_f_0.item():.6f}")
            print(f" True  nu_sigma_f[0] = {self.args.nu_sigma_f[0]:.6f}")
            err = abs(self.nu_sigma_f_0.item() - self.args.nu_sigma_f[0])
            rel = err / max(abs(self.args.nu_sigma_f[0]), 1e-12)
            print(f" Abs err = {err:.6e} | Rel err = {rel*100:.3f}%")
            print(f"{'='*70}")

    # ============================================================
    # 绘图：归一化通量切片对比（2×3）+ 反演收敛历史
    # ============================================================
    def plot_and_save(self, epoch, save_dir):
        if self.rank != 0 or not self.ref_data:
            return
        # 进入评估前先同步：CUDA 异步报错会在此暴露训练阶段的真实错误（若有）
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        with torch.no_grad():
            # PINN: meshgrid('ij') -> (nx, ny, nz)；参考: (nz, ny, nx)
            phi_pinn = self.evaluate_scalar_flux(
                self.ref_X_flat, self.ref_Y_flat, self.ref_Z_flat
            ).reshape(len(self.ref_x), len(self.ref_y), len(self.ref_z))

            phi_pinn_mean = phi_pinn.mean()
            phi_pinn_norm = phi_pinn / phi_pinn_mean if phi_pinn_mean > 1e-12 else phi_pinn
            phi_openmc = self.ref_phi
            phi_openmc_mean = phi_openmc.mean()
            phi_openmc_norm = phi_openmc / phi_openmc_mean if phi_openmc_mean > 1e-12 else phi_openmc

            iy_mid = len(self.ref_y) // 2
            iz_mid = len(self.ref_z) // 2

            fig, axes = plt.subplots(2, 3, figsize=(18, 10))

            im00 = axes[0, 0].imshow(phi_pinn_norm[:, :, iz_mid].cpu().numpy().T,
                                     origin='lower', cmap='viridis')
            axes[0, 0].set_title('PINN Norm XY (z=mid)')
            fig.colorbar(im00, ax=axes[0, 0])
            im01 = axes[0, 1].imshow(phi_openmc_norm[iz_mid, :, :].cpu().numpy(),
                                     origin='lower', cmap='viridis')
            axes[0, 1].set_title('Ref Norm XY (z=mid)')
            fig.colorbar(im01, ax=axes[0, 1])
            err_xy = torch.abs(phi_pinn_norm[:, :, iz_mid].T - phi_openmc_norm[iz_mid, :, :]) \
                / (phi_openmc_norm[iz_mid, :, :] + 1e-12)
            im02 = axes[0, 2].imshow(err_xy.cpu().numpy(), origin='lower', cmap='hot_r', vmax=0.5)
            axes[0, 2].set_title(f'Err XY (max={err_xy.max():.3f})')
            fig.colorbar(im02, ax=axes[0, 2])

            im10 = axes[1, 0].imshow(phi_pinn_norm[:, iy_mid, :].cpu().numpy().T,
                                     origin='lower', cmap='viridis')
            axes[1, 0].set_title('PINN Norm XZ (y=mid)')
            fig.colorbar(im10, ax=axes[1, 0])
            im11 = axes[1, 1].imshow(phi_openmc_norm[:, iy_mid, :].cpu().numpy(),
                                     origin='lower', cmap='viridis')
            axes[1, 1].set_title('Ref Norm XZ (y=mid)')
            fig.colorbar(im11, ax=axes[1, 1])
            err_xz = torch.abs(phi_pinn_norm[:, iy_mid, :].T - phi_openmc_norm[:, iy_mid, :]) \
                / (phi_openmc_norm[:, iy_mid, :] + 1e-12)
            im12 = axes[1, 2].imshow(err_xz.cpu().numpy(), origin='lower', cmap='hot_r', vmax=0.5)
            axes[1, 2].set_title(f'Err XZ (max={err_xz.max():.3f})')
            fig.colorbar(im12, ax=axes[1, 2])

            plt.suptitle(f'Epoch {epoch+1} | '
                         f'$\\nu\\sigma_f$[0]={self.nu_sigma_f_0.item():.4f} '
                         f'(true {self.args.nu_sigma_f[0]:.4f}) | '
                         f'$k_{{eff}}$={self.keff_ref:.5f}', fontsize=13)
            plt.tight_layout()
            plot_path = os.path.join(save_dir, f"inverse_epoch_{epoch+1}_slices.png")
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f" [PLOT] Saved slice comparison: {plot_path}")

            # ---------- 反演收敛历史 ----------
            if len(self.history) > 1:
                ep_arr = [h['epoch'] for h in self.history]
                fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

                axes[0].plot(ep_arr, [h['nu_sigma_f_0'] for h in self.history], 'b-', lw=1.5)
                axes[0].axhline(self.args.nu_sigma_f[0], color='r', ls='--',
                                label=f"True = {self.args.nu_sigma_f[0]:.4f}")
                axes[0].set_xlabel('Epoch'); axes[0].set_ylabel(r'$\nu\sigma_f$[0]')
                axes[0].set_title('Inverted Parameter Convergence')
                axes[0].legend(); axes[0].grid(alpha=0.3)

                axes[1].semilogy(ep_arr, [h['loss_total'] for h in self.history], label='total')
                axes[1].semilogy(ep_arr, [h['loss_pde'] for h in self.history], label='pde')
                axes[1].semilogy(ep_arr, [h['loss_meas'] for h in self.history], label='meas')
                axes[1].semilogy(ep_arr, [h['loss_keff'] for h in self.history], label='keff')
                axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
                axes[1].set_title('Loss History'); axes[1].legend(); axes[1].grid(alpha=0.3)

                axes[2].plot(ep_arr, [h['k_rayleigh'] for h in self.history], 'g-', lw=1.5)
                axes[2].axhline(self.keff_ref, color='r', ls='--',
                                label=f'$k_{{eff}}^{{ref}}$ = {self.keff_ref:.5f}')
                axes[2].set_xlabel('Epoch'); axes[2].set_ylabel(r'$k_{Rayleigh}$')
                axes[2].set_title('Rayleigh Quotient $k_{eff}$')
                axes[2].legend(); axes[2].grid(alpha=0.3)

                plt.tight_layout()
                hist_path = os.path.join(save_dir, f"inverse_epoch_{epoch+1}_history.png")
                plt.savefig(hist_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f" [PLOT] Saved convergence history: {hist_path}")

    def save_checkpoint(self, save_dir, epoch):
        if self.rank != 0:
            return
        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model_raw.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'nu_sigma_f_0': self.nu_sigma_f_0.item(),
            'history': self.history,
            'args': vars(self.args),
            'scaler_state_dict': self.scaler.state_dict() if self.scaler is not None else None,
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
            k_rayleigh=np.array([h['k_rayleigh'] for h in self.history]),
            nu_sigma_f_0=np.array([h['nu_sigma_f_0'] for h in self.history]),
            lr=np.array([h['lr'] for h in self.history])
        )
        print(f" [HIST] History saved to {save_dir}")

    def verify_hard_constraints(self, n_check=500):
        """精简版硬约束检查：界面连续性 + 真空入射 + 反射对称"""
        if not self.is_hard or self.rank != 0:
            return
        print("\n" + "=" * 70)
        print(" HARD CONSTRAINT VERIFICATION (3D, inverse)")
        print("=" * 70)
        eps = 1e-7
        margin = 3 * self.model.delta
        with torch.no_grad(), self._amp_ctx():
            for axis, interfaces in (('x', self.interfaces_x),
                                     ('y', self.interfaces_y),
                                     ('z', self.interfaces_z)):
                for vi in interfaces:
                    x_s = torch.rand(n_check, device=device) * self.x_end
                    y_s = torch.rand(n_check, device=device) * self.y_end
                    z_s = torch.rand(n_check, device=device) * self.z_end
                    if axis == 'x':
                        x_s = torch.full((n_check,), vi, device=device)
                        pa = (x_s - eps, y_s, z_s); pb = (x_s + eps, y_s, z_s)
                    elif axis == 'y':
                        y_s = torch.full((n_check,), vi, device=device)
                        pa = (x_s, y_s - eps, z_s); pb = (x_s, y_s + eps, z_s)
                    else:
                        z_s = torch.full((n_check,), vi, device=device)
                        pa = (x_s, y_s, z_s - eps); pb = (x_s, y_s, z_s + eps)
                    mx = self.mu_eval_x[:1].expand(n_check)
                    my = self.mu_eval_y[:1].expand(n_check)
                    mz = self.mu_eval_z[:1].expand(n_check)
                    psi_a = self.model(pa[0], pa[1], pa[2], mx, my, mz)
                    psi_b = self.model(pb[0], pb[1], pb[2], mx, my, mz)
                    print(f" Interface {axis}={vi:.3f}: max|Δψ| = {(psi_a-psi_b).abs().max():.3e}")

            vac_faces = [
                ('Left', self.args.bc_left, torch.zeros(n_check, device=device), 'x', +1.0),
                ('Right', self.args.bc_right, torch.full((n_check,), self.x_end, device=device), 'x', -1.0),
                ('Bottom', self.args.bc_bottom, torch.zeros(n_check, device=device), 'y', +1.0),
                ('Top', self.args.bc_top, torch.full((n_check,), self.y_end, device=device), 'y', -1.0),
                ('Front', self.args.bc_front, torch.zeros(n_check, device=device), 'z', +1.0),
                ('Back', self.args.bc_back, torch.full((n_check,), self.z_end, device=device), 'z', -1.0),
            ]
            for name, bc, fixed, ax, sgn in vac_faces:
                if bc != 'V':
                    continue
                x_s = torch.rand(n_check, device=device) * (self.x_end - 2*margin) + margin
                y_s = torch.rand(n_check, device=device) * (self.y_end - 2*margin) + margin
                z_s = torch.rand(n_check, device=device) * (self.z_end - 2*margin) + margin
                if ax == 'x':
                    x_s = fixed
                    mu_axis, mask = self.mu_eval_x, (self.mu_eval_x * sgn > 0)
                elif ax == 'y':
                    y_s = fixed
                    mu_axis, mask = self.mu_eval_y, (self.mu_eval_y * sgn > 0)
                else:
                    z_s = fixed
                    mu_axis, mask = self.mu_eval_z, (self.mu_eval_z * sgn > 0)
                if not mask.any():
                    continue
                n_in = mask.sum().item()
                psi_v = self.model(
                    x_s.repeat_interleave(n_in), y_s.repeat_interleave(n_in),
                    z_s.repeat_interleave(n_in),
                    self.mu_eval_x[mask].repeat(n_check),
                    self.mu_eval_y[mask].repeat(n_check),
                    self.mu_eval_z[mask].repeat(n_check))
                print(f" BC {name} (V): max|ψ_in| = {psi_v.abs().max():.3e}")
        print("=" * 70 + "\n")


# ============================================================
# 多进程启动入口（与 train_3d_8region.py 完全一致）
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
        torch.set_float32_matmul_precision('high')

    import random
    # 种子拆分（与正问题一致）：
    # ① 模型初始化：所有 rank 使用同一种子（数据并行要求初始权重一致）
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    n_reg = (len(args.interfaces_x) + 1) * (len(args.interfaces_y) + 1) * (len(args.interfaces_z) + 1)
    assert len(args.sigma_t) == n_reg
    assert len(args.sigma_s) == n_reg
    assert len(args.nu_sigma_f) == n_reg

    case_dir = os.path.join(args.save_dir, f"3d_inverse_{args.bc_mode}_seed{args.seed}")
    os.makedirs(case_dir, exist_ok=True)
    if rank == 0:
        print(f"\n[SETUP] Case directory: {case_dir}")

    trainer = InverseTrainer3D(args, rank=rank, local_rank=local_rank, world_size=world_size)

    # ② 采样 RNG：按 rank 偏移（各卡采不同的点，配合梯度平均即真数据并行）
    #    注：测量噪声已在 Trainer 构建期间（同种子阶段）生成，各 rank 一致
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed + rank)
        torch.cuda.manual_seed_all(args.seed + rank)

    trainer.verify_hard_constraints(n_check=500)
    trainer.train(case_dir)
    trainer.save_history(case_dir)

    # 最终评估与输出仅 rank0 执行（evaluate_scalar_flux 无集合通信，其余 rank 直接跳过）
    if rank == 0:
        with torch.no_grad():
            nx, ny, nz = 50, 50, 50
            x_eval = torch.linspace(0, args.x_end, nx, device=device)
            y_eval = torch.linspace(0, args.y_end, ny, device=device)
            z_eval = torch.linspace(0, args.z_end, nz, device=device)
            X, Y, Z = torch.meshgrid(x_eval, y_eval, z_eval, indexing='ij')
            phi_eval = trainer.evaluate_scalar_flux(
                X.reshape(-1), Y.reshape(-1), Z.reshape(-1)).reshape(nx, ny, nz)
            phi_eval = phi_eval / phi_eval.mean()
            np.savez(os.path.join(case_dir, args.output),
                     x=x_eval.cpu().numpy(), y=y_eval.cpu().numpy(), z=z_eval.cpu().numpy(),
                     scalar_flux=phi_eval.cpu().numpy(),
                     keff=trainer.keff_ref,
                     nu_sigma_f_inferred=trainer.nu_sigma_f_0.item(),
                     nu_sigma_f_true=args.nu_sigma_f[0],
                     interfaces_x=np.array(args.interfaces_x),
                     interfaces_y=np.array(args.interfaces_y),
                     interfaces_z=np.array(args.interfaces_z),
                     sigma_t=np.array(args.sigma_t), sigma_s=np.array(args.sigma_s),
                     nu_sigma_f=np.array([trainer.nu_sigma_f_0.item()] + args.nu_sigma_f[1:]))
            print(f"\n Final output saved: {os.path.join(case_dir, args.output)}")

        with open(os.path.join(case_dir, "config.txt"), "w") as f:
            for k, v in sorted(vars(args).items()):
                f.write(f"{k}: {v}\n")
            f.write(f"\ncase_dir: {case_dir}\n")
            f.write(f"final_nu_sigma_f_0: {trainer.nu_sigma_f_0.item():.6f}\n")
            f.write(f"true_nu_sigma_f_0: {args.nu_sigma_f[0]:.6f}\n")
            f.write(f"keff_ref: {trainer.keff_ref:.6f}\n")
        print("\n" + "=" * 70)
        print(f" 3D 8-Region INVERSE PINN Completed")
        print(f" Directory: {case_dir}")
        print(f" Final nu_sigma_f[0] = {trainer.nu_sigma_f_0.item():.6f} "
              f"(True = {args.nu_sigma_f[0]:.6f})")
        print("=" * 70)

    if world_size > 1:
        dist.destroy_process_group()

def main():
    import sys
    # 多卡：--gpus "0,1,2,3" 选定物理卡（与正问题一致），随后 mp.spawn
    if '--gpus' in sys.argv:
        idx = sys.argv.index('--gpus')
        if idx + 1 < len(sys.argv):
            gpus_str = sys.argv[idx + 1]
            os.environ['CUDA_VISIBLE_DEVICES'] = gpus_str

    parser = argparse.ArgumentParser(
        description='3D 8-Region PINN Inverse: infer nu_sigma_f[0] with Rayleigh k_eff constraint')
    # Geometry
    parser.add_argument('--x_end', type=float, default=1.0)
    parser.add_argument('--y_end', type=float, default=1.0)
    parser.add_argument('--z_end', type=float, default=1.0)
    parser.add_argument('--interfaces_x', type=float, nargs='+', default=[0.5])
    parser.add_argument('--interfaces_y', type=float, nargs='+', default=[0.5])
    parser.add_argument('--interfaces_z', type=float, nargs='+', default=[0.5])
    # Materials（nu_sigma_f[0] 为真实值，仅用于最终误差评估；初值由 nu_sigma_f_init 给定）
    parser.add_argument('--sigma_t', type=float, nargs='+',
                        default=[1.0, 0.8, 0.8, 1.0, 0.8, 1.0, 1.0, 0.8])
    parser.add_argument('--sigma_s', type=float, nargs='+',
                        default=[0.7, 0.75, 0.75, 0.7, 0.75, 0.7, 0.7, 0.75])
    parser.add_argument('--nu_sigma_f', type=float, nargs='+',
                        default=[0.8, 0.0, 0.0, 0.8, 0.0, 0.8, 0.8, 0.0])
    parser.add_argument('--nu_sigma_f_init', type=float, default=0.5,
                        help='Initial guess for nu_sigma_f[0]')
    # Boundary conditions（与正问题 CASE 保持一致）
    parser.add_argument('--bc_left', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_right', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_bottom', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_top', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_front', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_back', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_mode', type=str, default='all_hard_buffer',
                        choices=['all_hard_buffer', 'all_soft'])

    parser.add_argument('--vacuum_mode', type=str, default='ie',
                        choices=['ie', 'char'])


    # k_eff（已知固定；<=0 时从 ref_path 读取）
    parser.add_argument('--keff_ref', type=float, default=0.0)
    # Network
    parser.add_argument('--delta', type=float, default=0.05)
    parser.add_argument('--fourier_dim', type=int, default=64)
    parser.add_argument('--n_hidden', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--fourier_sigma', type=float, default=1.0)
    parser.add_argument('--use_checkpoint', action=argparse.BooleanOptionalAction, default=True,
                        help='Per-net gradient checkpointing (use_reentrant=False). Default ON.')
    # Optimizer
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--grad_clip', type=float, default=10.0)
    # Sampling（n_interior 为全局采样预算，多卡时按 GPU_MEM 加权划分）
    parser.add_argument('--n_interior', type=int, default=8000)
    parser.add_argument('--n_bc_per_face', type=int, default=500)
    parser.add_argument('--boundary_sample_ratio', type=float, default=0.1)
    parser.add_argument('--interface_sample_ratio', type=float, default=0.1)
    parser.add_argument('--pde_chunk_size', type=int, default=4000,
                        help='PDE chunk size (points). OOM 时降回 8000/6000/4000')
    # Angles
    parser.add_argument('--angle_method', type=str, default='level_symmetric',
                        choices=['standard_sn', 'level_symmetric'])
    parser.add_argument('--sn_order', type=int, default=6,
                        help='standard_sn: n_angles=sn_order^2; level_symmetric: n_angles=N(N+2)')
    # Loss weights
    parser.add_argument('--w_pde', type=float, default=1.0)
    parser.add_argument('--w_meas', type=float, default=500.0)

    parser.add_argument('--w_bc', type=float, default=200.0)
    parser.add_argument('--w_if', type=float, default=200.0)

    parser.add_argument('--w_keff', type=float, default=10.0,
                        help='Weight for Rayleigh quotient k_eff loss')

    parser.add_argument('--n_leak_sample', type=int, default=2000,
                        help='Boundary samples per face for leakage integral')
    # Rayleigh grid
    parser.add_argument('--rayleigh_grid', type=int, default=20,
                        help='Rule grid size per axis for Rayleigh quotient (default 20^3)')

    parser.add_argument('--rayleigh_chunk', type=int, default=8000,
                        help='Chunk size (points) for Rayleigh flux evaluation')
    # Measurements
    parser.add_argument('--n_measurements', type=int, default=512,
                        help='Number of measurement points (rounded to nearest cube, default ~8^3)')
    parser.add_argument('--meas_noise', type=float, default=0.0,
                        help='Relative Gaussian noise on measurements, e.g. 0.005 = 0.5%%')
    # Training
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--epochs', type=int, default=20000)
    parser.add_argument('--log_freq', type=int, default=500)
    parser.add_argument('--save_freq', type=int, default=500)
    parser.add_argument('--plot_freq', type=int, default=500)
    
    # AMP
    parser.add_argument('--amp_dtype', type=str, default='bf16', choices=['fp16', 'bf16', 'fp32'],
                        help='AMP dtype. bf16 falls back to fp16 if unsupported.')
    # I/O
    parser.add_argument('--ref_path', type=str, default='sn3d_s6.npz')
    parser.add_argument('--output', type=str, default='inverse_output.npz')
    parser.add_argument('--save_dir', type=str, default='case3d_inverse_results')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=30)
    parser.add_argument('--gpus', type=str, default=None,
                        help='Comma-separated GPU IDs, e.g. "0,1,2". Use all if not specified.')

    args = parser.parse_args()

    # 与正问题一致：无 RANK 环境变量时 mp.spawn（自动检测可见卡数），
    # 有 RANK（torchrun 外部启动）时直接进入训练
    if 'RANK' not in os.environ:
        nprocs = torch.cuda.device_count() if torch.cuda.is_available() else 1
        mp.spawn(run_worker, args=(args,), nprocs=nprocs, join=True)
    else:
        _run_training(args)

if __name__ == '__main__':
    main()
