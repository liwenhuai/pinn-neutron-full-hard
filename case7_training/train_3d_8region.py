#!/usr/bin/env python3
"""
train_3d_8region.py - 3D Eight-Region Single-Group Neutron Transport PINN
【2026-07 修订版：适配 net3d_8region.py + 真数据并行 + 混合精度 + 梯度检查点】

本版修改（net3d_8region.py 保持不变）：
1. 【适配】import 改为 net3d_8region；Hard/Soft 构造参数与新版 net 对齐
   （移除 node_hidden/node_layers，新增 use_checkpoint）。
2. 【显存】--use_checkpoint 默认开启：27 个节点网络逐段梯度检查点
   （use_reentrant=False，支持 PDE 二阶导 create_graph=True），
   激活显存由"全层保存"降为"仅存输入"，叠合 bf16 约为原 fp32 全保存的 1/4 以下。
3. 【通信：CUDA 利用率关键】梯度同步由"逐参数 all_reduce"（27 个网络、
   数百个小张量、通信被延迟主导）改为"扁平化后单次 all_reduce"
   （_flatten_dense_tensors 一次拷贝 + 一次通信 + 一次回写）。
4. 【计算图深度】region_total_count 不再构造 (N×n_ang) 扩展坐标张量：
   区域归属与角度无关，直接对 N 个点 bincount 后乘 n_ang，
   省去每 epoch 一次大张量构造与 8 次 GPU 同步。
5. 【AMP】API 换为 torch.amp（autocast('cuda', dtype=...) / GradScaler('cuda')），
   默认 bf16 不变（Ampere+ 免 GradScaler；不支持自动回退 fp16）。
6. 【利用率】默认 pde_chunk_size 6000 -> 8000（checkpoint+bf16 显存充裕，
   更大 chunk = 更大 kernel = 更高 SM 占用；OOM 时降回 6000/4000）；
   set_float32_matmul_precision('high')；epoch 计时打印。
7. 【保存】checkpoint 统一用 model_raw.state_dict()，避免 torch.compile
   引入 _orig_mod 前缀导致无法续训。

【2026-07 修订版 v2】：
8. 【角度求积：k_eff 系统偏差】新增 Level-Symmetric S_N 求积集
   （--angle_method level_symmetric，默认）。三轴置换对称、无极点畸变，
   权重由矩条件（Σw=4π, Σw·μx⁴=4π/5, Σw·μx²μy²=4π/15）精确求解并
   运行时 assert 校验。S8=80 方向（旧 product quadrature S8=64）。
9. 【CUDA 利用率：去隐式同步】PDE chunk 循环内 0 次 GPU 同步：
   区域残差聚合由 "8×(mask+any)" 改为 scatter_add_（数学严格等价）；
   日志量 GPU 上 detach 累加，循环外一次 .item()；
   rid_all 复用 chunk 级区域索引 repeat_interleave（省 3 次大张量 searchsorted）。
   旧实现每 chunk ≥10 次同步，是利用率 30-50% 的直接原因之一。
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import argparse
import copy
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
# 分布式辅助函数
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

def reduce_mean(tensor, world_size):
    if world_size > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= world_size
    return tensor

def sync_grads_flat(model, world_size):
    """【关键优化】梯度扁平化后单次 all_reduce。

    旧实现：for p in model.parameters(): dist.all_reduce(p.grad)
    27 个独立网络 => 数百个小张量通信，gloo/NCCL 下均被延迟主导，
    每 epoch 通信开销可达数十 ms 且 GPU 空转，是 CUDA 利用率低的主因。

    本实现：一次 _flatten_dense_tensors 拷贝 -> 一次 all_reduce -> 一次回写，
    数学上与逐参数平均严格等价。
    """
    if world_size == 1:
        return
    params = list(model.parameters())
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
# 3D 角度离散（Product Quadrature: Gauss-Legendre + Uniform Azimuthal）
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

# ============================================================
# Level-Symmetric S_N 求积集（3D 全球面，N 为偶数，支持 S2/S4/S6/S8）
#
# 与 product quadrature 的区别：
#   - 三轴置换对称（μx/μy/μz 可交换），无极点方向密度畸变；
#   - 权重由轴偶阶矩条件精确求解：Σw·μx^(2k) = 4π/(2k+1), k=0,2,3,...
#     （k=1 由置换对称性自动满足）。注意不能用 μx²μy² 混合矩：
#     该矩矩阵行近线性相关（cond~1e17），数值奇异；轴矩条件 cond~5e2，
#     解出的权重与经典 LS 表值一致（已校验）。生成后 assert 复核。
# 方向数 n_angles = N(N+2)：S2=8, S4=24, S6=48, S8=80。
# ============================================================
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

    # 轨道：0-indexed (i<=j<=k) 且 i+j+k = L-1（等价 1-indexed 和为 L+1 = N/2+1... 即 LS 构造规则）
    orbits = []
    for i in range(L):
        for j in range(i, L):
            k = (L - 1) - i - j
            if k >= j:
                orbits.append((i, j, k))

    # 每个轨道：全排列 × 全符号 -> 全球面方向集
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
    # 轴偶阶矩条件：Σw·μx^(2k) = 4π/(2k+1)，取 k=0,2,3（k=1 对称性自动满足）
    # 轨道数 = 未知权重数（S4:1轨, S6:2轨, S8:3轨）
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

    # 运行时校验：模长、权重和、二阶矩（对称性自动满足的项也要复核）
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
        # 混合矩不属约束条件（LS 性质），仅作诊断：应接近 4π/15
        m22 = (all_w * all_dirs[:, 0] ** 2 * all_dirs[:, 1] ** 2).sum()
        assert abs(m22 - 4 * np.pi / 15) < 1e-3, f"Σw·μx²μy²={m22} 偏离 4π/15 过多"

    return (all_dirs[:, 0].astype(np.float64), all_dirs[:, 1].astype(np.float64),
            all_dirs[:, 2].astype(np.float64), all_w.astype(np.float64))

def generate_sn_angles_3d(sn_order, dev, angle_method='standard_sn'):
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

class SourceIterationTrainer3D:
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

        self.sigma_t = torch.tensor(args.sigma_t, dtype=torch.float32, device=device)
        self.sigma_s = torch.tensor(args.sigma_s, dtype=torch.float32, device=device)
        self.nu_sigma_f = torch.tensor(args.nu_sigma_f, dtype=torch.float32, device=device)
        self.sigma_a = self.sigma_t - self.sigma_s

        # 训练脚本初始化后打印一次（rank 0）
        Q = (self.sigma_s + self.nu_sigma_f / 1.0) / (4.0 * np.pi)  # φ_old=1

        # === 3D 角度离散 ===
        self.mu_x, self.mu_y, self.mu_z, self.w = generate_sn_angles_3d(
            args.sn_order, device, angle_method=args.angle_method
        )
        self.n_angles = len(self.mu_x)
        self.mu_eval_x, self.mu_eval_y, self.mu_eval_z, self.w_eval = self.mu_x, self.mu_y, self.mu_z, self.w
        self.n_eval_angles = len(self.mu_eval_x)

        if self.rank == 0:
            print(f" [ANGLES] method={args.angle_method}, sn_order={args.sn_order}, "
                  f"n_angles={self.n_angles}, w_sum={self.w.sum().item():.6f} (4π={4*np.pi:.6f})")
            print(f" [DIAG] zero-solution loss floor = mean(Q^2) = {(Q**2).mean().item():.4e}")

        self.ref_data = None
        if os.path.exists(args.ref_path):
            if self.rank == 0:
                print(f"[REF] Loading reference data from {args.ref_path}")
            ref_npz = np.load(args.ref_path)
            self.ref_x = torch.tensor(ref_npz['x'], dtype=torch.float32, device=device)
            self.ref_y = torch.tensor(ref_npz['y'], dtype=torch.float32, device=device)
            self.ref_z = torch.tensor(ref_npz['z'], dtype=torch.float32, device=device)
            X_ref, Y_ref, Z_ref = torch.meshgrid(self.ref_x, self.ref_y, self.ref_z, indexing='ij')
            self.ref_X_flat = X_ref.reshape(-1)
            self.ref_Y_flat = Y_ref.reshape(-1)
            self.ref_Z_flat = Z_ref.reshape(-1)

            if 'scalar_flux' in ref_npz:
                self.ref_phi = torch.tensor(ref_npz['scalar_flux'], dtype=torch.float32, device=device)
            else:
                self.ref_phi = torch.tensor(ref_npz['phi'], dtype=torch.float32, device=device)

            # OpenMC 导出顺序为 (nz, ny, nx)；若为一维则按此顺序 reshape
            if self.ref_phi.dim() == 1:
                self.ref_phi = self.ref_phi.reshape(
                    len(self.ref_z), len(self.ref_y), len(self.ref_x)
                )

            self.ref_keff = float(ref_npz['keff']) if 'keff' in ref_npz else 0.0
            if self.rank == 0:
                print(f"[REF] Reference k_eff = {self.ref_keff:.6f}")
            self.ref_data = ref_npz
        else:
            if self.rank == 0:
                print(f"[REF] Warning: Reference file {args.ref_path} not found.")

        # ===== 网络与 k_eff 初始化（与 net3d_8region.py 构造签名对齐）=====
        if self.is_hard:
            self.model = HardInterfaceNet3D(
                x_end=args.x_end, y_end=args.y_end, z_end=args.z_end,
                interfaces_x=args.interfaces_x, interfaces_y=args.interfaces_y, interfaces_z=args.interfaces_z,
                bc_left=args.bc_left, bc_right=args.bc_right,
                bc_bottom=args.bc_bottom, bc_top=args.bc_top,
                bc_front=args.bc_front, bc_back=args.bc_back,
                sigma_t=args.sigma_t, sigma_s=args.sigma_s, nu_sigma_f=args.nu_sigma_f,
                bc_mode='all_hard_buffer', delta=args.delta,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden,
                n_layers=args.n_layers, sigma=args.fourier_sigma,vacuum_mode=args.vacuum_mode,
                use_checkpoint=args.use_checkpoint, vacuum_indicator=args.vacuum_indicator,
                vacuum_form=args.vacuum_form
            ).to(device)
        else:
            self.model = SoftInterfaceNet3D(
                x_end=args.x_end, y_end=args.y_end, z_end=args.z_end,
                interfaces_x=args.interfaces_x, interfaces_y=args.interfaces_y, interfaces_z=args.interfaces_z,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden,
                n_layers=args.n_layers, sigma=args.fourier_sigma,
                use_checkpoint=args.use_checkpoint
            ).to(device)

        # 保留未编译模型引用（供 checkpoint / phi_old_from_net 深拷贝使用）
        self.model_raw = self.model
        # 上一轮网络（固定源）与全局归一化尺度
        self.model_old = None
        self.phi_old_scale = 1.0

        self.k_eff = torch.tensor(args.keff_init, dtype=torch.float32, device=device)

        # ===== Optimizer & Scheduler =====
        self.base_lr = args.lr
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=1.0, end_factor=0.1, total_iters=self.args.inner_epochs
        )

        # ===== 混合精度设置（bf16/fp16/fp32，torch.amp 新 API）=====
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

        # 混合精度 GradScaler（仅 fp16 需要；bf16 动态范围与 fp32 相同，无需 scaler）
        self.scaler = GradScaler('cuda') if self.amp_dtype == torch.float16 else None

        if args.compile and hasattr(torch, 'compile'):
            if self.rank == 0:
                print(" [torch.compile] enabling...")
            self.model = torch.compile(self.model, dynamic=True, fullgraph=False)

        self.grad_clip = args.grad_clip

        self.nx_grid = 30
        self.ny_grid = 30
        self.nz_grid = 30
        self.x_grid = torch.linspace(0, self.x_end, self.nx_grid, device=device)
        self.y_grid = torch.linspace(0, self.y_end, self.ny_grid, device=device)
        self.z_grid = torch.linspace(0, self.z_end, self.nz_grid, device=device)
        self.phi_old = torch.ones((self.nx_grid, self.ny_grid, self.nz_grid),
                                   dtype=torch.float32, device=device).detach()

        if self.rank == 0:
            print(f" [INIT] guess ready. Mean={self.phi_old.mean().item():.4f}, "
                  f"Max={self.phi_old.max().item():.4f}")
            print(f" [METHOD] iterative | k_eff init: {self.k_eff.item():.5f}")
            print(f" [CKPT] use_checkpoint={args.use_checkpoint} | "
                  f"pde_chunk_size={args.pde_chunk_size}")

        self.outer_history = []
        self.inner_history = []

        # ===== 断点续训：恢复完整训练状态 =====
        self.start_outer = 0
        if getattr(args, 'resume', ''):
            self._resume_from_ckpt(args.resume)

    def _amp_ctx(self):
        """统一混合精度上下文（torch.amp.autocast，位置参数 device_type='cuda'）"""
        if self.amp_dtype is not None:
            return autocast('cuda', dtype=self.amp_dtype)
        return nullcontext()

    def region_idx(self, x, y, z):
        if len(self.interfaces_x) > 0:
            bx = torch.tensor(self.interfaces_x, device=x.device, dtype=x.dtype)
            idx_x = torch.searchsorted(bx, x, side='left')
        else:
            idx_x = torch.zeros_like(x, dtype=torch.long)
        if len(self.interfaces_y) > 0:
            by = torch.tensor(self.interfaces_y, device=y.device, dtype=y.dtype)
            idx_y = torch.searchsorted(by, y, side='left')
        else:
            idx_y = torch.zeros_like(y, dtype=torch.long)
        if len(self.interfaces_z) > 0:
            bz = torch.tensor(self.interfaces_z, device=z.device, dtype=z.dtype)
            idx_z = torch.searchsorted(bz, z, side='left')
        else:
            idx_z = torch.zeros_like(z, dtype=torch.long)
        return idx_x * self.n_regions_y * self.n_regions_z + idx_y * self.n_regions_z + idx_z

    def _interp_phi_old(self, x, y, z):
        x = torch.clamp(x, 0.0, self.x_end)
        y = torch.clamp(y, 0.0, self.y_end)
        z = torch.clamp(z, 0.0, self.z_end)
        ix = torch.searchsorted(self.x_grid.contiguous(), x.contiguous()) - 1
        ix = torch.clamp(ix, 0, len(self.x_grid) - 2)
        iy = torch.searchsorted(self.y_grid.contiguous(), y.contiguous()) - 1
        iy = torch.clamp(iy, 0, len(self.y_grid) - 2)
        iz = torch.searchsorted(self.z_grid.contiguous(), z.contiguous()) - 1
        iz = torch.clamp(iz, 0, len(self.z_grid) - 2)

        x0, x1 = self.x_grid[ix], self.x_grid[ix + 1]
        y0, y1 = self.y_grid[iy], self.y_grid[iy + 1]
        z0, z1 = self.z_grid[iz], self.z_grid[iz + 1]
        tx = (x - x0) / (x1 - x0 + 1e-12)
        ty = (y - y0) / (y1 - y0 + 1e-12)
        tz = (z - z0) / (z1 - z0 + 1e-12)

        phi000 = self.phi_old[ix, iy, iz]
        phi100 = self.phi_old[ix + 1, iy, iz]
        phi010 = self.phi_old[ix, iy + 1, iz]
        phi110 = self.phi_old[ix + 1, iy + 1, iz]
        phi001 = self.phi_old[ix, iy, iz + 1]
        phi101 = self.phi_old[ix + 1, iy, iz + 1]
        phi011 = self.phi_old[ix, iy + 1, iz + 1]
        phi111 = self.phi_old[ix + 1, iy + 1, iz + 1]

        return ((1 - tx) * (1 - ty) * (1 - tz) * phi000 +
                tx * (1 - ty) * (1 - tz) * phi100 +
                (1 - tx) * ty * (1 - tz) * phi010 +
                tx * ty * (1 - tz) * phi110 +
                (1 - tx) * (1 - ty) * tz * phi001 +
                tx * (1 - ty) * tz * phi101 +
                (1 - tx) * ty * tz * phi011 +
                tx * ty * tz * phi111)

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
        x = x[perm]
        y = y[perm]
        z = z[perm]
        return x, y, z

    # ============================================================
    # PDE Loss: fixed source (iterative) — 真 chunking：每个 chunk 内立即 backward
    # ============================================================
    def compute_pde_loss_fixed_source_chunked(self, x, y, z, chunk_size=200000,eps_t=1.0):
        """【去同步版】每 chunk 0 次 GPU 同步，整个函数仅在返回前同步 1 次。

        旧实现每 chunk 至少 10 次隐式同步：
          - for r in range(8): mask_r=(rid==r); if mask_r.any()  -> 8 次 .any() 同步
          - phi_chunk.sum().item() / loss_pde_chunk.item()        -> 2 次取值同步
        本实现：
          - 区域残差平方和用 scatter_add_ 聚合，分母常驻 GPU，数学上与旧版
            "sq_sum / region_total_count[r]" 严格等价（零计数区域分子恒为 0，
            clamp(min=1) 仅保护除零）；
          - 日志量（phi 和、loss 值）在 GPU 上以 detach 张量累加，循环外一次 .item()；
          - rid_all 不再对 (N×n_ang) 扩展坐标重算 region_idx，
            直接 rid_chunk.repeat_interleave(n_ang)（区域归属与角度无关，严格等价）。
        """
        N_pts = x.shape[0]
        n_ang = self.n_angles

        with torch.no_grad():
            rid_pts = self.region_idx(x, y, z)
            # 归一化分母常驻 GPU（整个 epoch 只算这一次）
            region_denom = (torch.bincount(rid_pts, minlength=self.n_regions) * n_ang
                            ).clamp(min=1).to(torch.float32)

        # 固定源方式：net（上一轮网络直接评估）或 grid（50^3 网格三线性插值）
        use_net_source = (getattr(self.args, 'phi_old_from_net', False)
                          and self.model_old is not None)

        phi_sum_t = torch.zeros((), device=device)   # GPU 上累加，无同步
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
            # 区域归属与角度无关：复用 chunk 级索引，省去 3 次大张量 searchsorted
            rid_all = rid_chunk.repeat_interleave(n_ang)

            # 固定源 φ_old（归一化到均值≈1，两种方式保持同一尺度约定）
            if use_net_source:
                with torch.no_grad():
                    psi_old = self.model_old(x_all, y_all, z_all, mu_x_all, mu_y_all, mu_z_all)
                    phi_old_pts = torch.sum(
                        psi_old.reshape(n_c, n_ang) * self.w.unsqueeze(0), dim=1)
                    phi_old_pts = torch.clamp(phi_old_pts, min=0.0) / self.phi_old_scale
                    phi_old_all = phi_old_pts.repeat_interleave(n_ang)
            else:
                phi_old_all = self._interp_phi_old(x_chunk, y_chunk, z_chunk).repeat_interleave(n_ang)

            scatter_source = self.sigma_s[rid_all] * phi_old_all / (4.0 * np.pi)
            fission_source = self.nu_sigma_f[rid_all] * phi_old_all / (4.0 * np.pi * self.k_eff)
            absorption = self.sigma_t[rid_all] * psi_all

            residual = eps_t*stream + absorption - scatter_source - fission_source


            # scatter 聚合：替代 for r + mask.any()（消除 8 次同步/chunk）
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

        # 整个 PDE 计算仅此处一次 GPU 同步
        loss_pde_total = loss_log_t.item()
        phi_mean_val = (phi_sum_t / max(N_pts, 1)).item()
        return loss_pde_total, phi_mean_val

    def compute_bc_loss(self):
        if self.is_hard:
            return torch.tensor(0.0, device=device)
        bc_loss = torch.tensor(0.0, device=device)
        n_bc = self.args.n_bc_per_face
        n_ang = self.n_angles
        boundaries = [
            ('left', self.args.bc_left, torch.zeros(n_bc, device=device), torch.rand(n_bc, device=device) * self.y_end,
             torch.rand(n_bc, device=device) * self.z_end, 'x'),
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
                mu_x_rep = self.mu_x.repeat(n_bc)
                mu_y_rep = self.mu_y.repeat(n_bc)
                mu_z_rep = self.mu_z.repeat(n_bc)
                psi = self.model(x_rep, y_rep, z_rep, mu_x_rep, mu_y_rep, mu_z_rep)
                if name == 'left':
                    mask_in = mu_x_rep > 0
                elif name == 'right':
                    mask_in = mu_x_rep < 0
                elif name == 'bottom':
                    mask_in = mu_y_rep > 0
                elif name == 'top':
                    mask_in = mu_y_rep < 0
                elif name == 'front':
                    mask_in = mu_z_rep > 0
                else:
                    mask_in = mu_z_rep < 0
                if mask_in.any():
                    bc_loss = bc_loss + (psi[mask_in] ** 2).mean()
            elif bc_type == 'R':
                x_rep = x_s.repeat_interleave(n_ang)
                y_rep = y_s.repeat_interleave(n_ang)
                z_rep = z_s.repeat_interleave(n_ang)
                mu_x_base = self.mu_x.repeat(n_bc)
                mu_y_base = self.mu_y.repeat(n_bc)
                mu_z_base = self.mu_z.repeat(n_bc)

                if reflect_axis == 'x':
                    mu_x_mirror = -mu_x_base; mu_y_mirror = mu_y_base; mu_z_mirror = mu_z_base
                elif reflect_axis == 'y':
                    mu_x_mirror = mu_x_base; mu_y_mirror = -mu_y_base; mu_z_mirror = mu_z_base
                else:
                    mu_x_mirror = mu_x_base; mu_y_mirror = mu_y_base; mu_z_mirror = -mu_z_base

                x_cat = torch.cat([x_rep, x_rep])
                y_cat = torch.cat([y_rep, y_rep])
                z_cat = torch.cat([z_rep, z_rep])
                mu_x_cat = torch.cat([mu_x_base, mu_x_mirror])
                mu_y_cat = torch.cat([mu_y_base, mu_y_mirror])
                mu_z_cat = torch.cat([mu_z_base, mu_z_mirror])
                psi_cat = self.model(x_cat, y_cat, z_cat, mu_x_cat, mu_y_cat, mu_z_cat)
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
            z_if = torch.rand(n_sample, device=device) * self.z_end
            x_rep = x_if.repeat_interleave(n_ang)
            y_rep = y_if.repeat_interleave(n_ang)
            z_rep = z_if.repeat_interleave(n_ang)
            mu_x_rep = self.mu_x.repeat(n_sample)
            mu_y_rep = self.mu_y.repeat(n_sample)
            mu_z_rep = self.mu_z.repeat(n_sample)
            psi_left = self.model(x_rep - 1e-6, y_rep, z_rep, mu_x_rep, mu_y_rep, mu_z_rep)
            psi_right = self.model(x_rep + 1e-6, y_rep, z_rep, mu_x_rep, mu_y_rep, mu_z_rep)
            loss_psi = ((psi_left - psi_right) ** 2).mean()
            loss_if += loss_psi
            phi_left = torch.sum(psi_left.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            phi_right = torch.sum(psi_right.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            loss_phi = ((phi_left - phi_right) ** 2).mean()
            loss_if += 0.1 * loss_phi

        for yi in self.interfaces_y:
            x_if = torch.rand(n_sample, device=device) * self.x_end
            y_if = torch.full((n_sample,), yi, device=device, requires_grad=True)
            z_if = torch.rand(n_sample, device=device) * self.z_end
            x_rep = x_if.repeat_interleave(n_ang)
            y_rep = y_if.repeat_interleave(n_ang)
            z_rep = z_if.repeat_interleave(n_ang)
            mu_x_rep = self.mu_x.repeat(n_sample)
            mu_y_rep = self.mu_y.repeat(n_sample)
            mu_z_rep = self.mu_z.repeat(n_sample)
            psi_bot = self.model(x_rep, y_rep - 1e-6, z_rep, mu_x_rep, mu_y_rep, mu_z_rep)
            psi_top = self.model(x_rep, y_rep + 1e-6, z_rep, mu_x_rep, mu_y_rep, mu_z_rep)
            loss_psi = ((psi_bot - psi_top) ** 2).mean()
            loss_if += loss_psi
            phi_bot = torch.sum(psi_bot.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            phi_top = torch.sum(psi_top.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            loss_phi = ((phi_bot - phi_top) ** 2).mean()
            loss_if += 0.1 * loss_phi

        for zi in self.interfaces_z:
            x_if = torch.rand(n_sample, device=device) * self.x_end
            y_if = torch.rand(n_sample, device=device) * self.y_end
            z_if = torch.full((n_sample,), zi, device=device, requires_grad=True)
            x_rep = x_if.repeat_interleave(n_ang)
            y_rep = y_if.repeat_interleave(n_ang)
            z_rep = z_if.repeat_interleave(n_ang)
            mu_x_rep = self.mu_x.repeat(n_sample)
            mu_y_rep = self.mu_y.repeat(n_sample)
            mu_z_rep = self.mu_z.repeat(n_sample)
            psi_front = self.model(x_rep, y_rep, z_rep - 1e-6, mu_x_rep, mu_y_rep, mu_z_rep)
            psi_back = self.model(x_rep, y_rep, z_rep + 1e-6, mu_x_rep, mu_y_rep, mu_z_rep)
            loss_psi = ((psi_front - psi_back) ** 2).mean()
            loss_if += loss_psi
            phi_front = torch.sum(psi_front.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            phi_back = torch.sum(psi_back.reshape(n_sample, n_ang) * self.w.unsqueeze(0), dim=1)
            loss_phi = ((phi_front - phi_back) ** 2).mean()
            loss_if += 0.1 * loss_phi

        return loss_if

    def evaluate_scalar_flux(self, x, y, z):
        N_pts = x.shape[0]
        n_ang = self.n_eval_angles
        chunk = min(N_pts, 20000)
        phi_all = torch.empty(N_pts, device=device, dtype=torch.float32)
        autocast_ctx = self._amp_ctx()
        with torch.no_grad():
            with autocast_ctx:
                for i in range(0, N_pts, chunk):
                    x_c = x[i:i + chunk]
                    y_c = y[i:i + chunk]
                    z_c = z[i:i + chunk]
                    n_c = x_c.shape[0]
                    x_rep = x_c.repeat_interleave(n_ang)
                    y_rep = y_c.repeat_interleave(n_ang)
                    z_rep = z_c.repeat_interleave(n_ang)
                    mu_x_rep = self.mu_eval_x.repeat(n_c)
                    mu_y_rep = self.mu_eval_y.repeat(n_c)
                    mu_z_rep = self.mu_eval_z.repeat(n_c)
                    psi = self.model(x_rep, y_rep, z_rep, mu_x_rep, mu_y_rep, mu_z_rep)
                    psi_mat = psi.reshape(n_c, n_ang)
                    phi_all[i:i + chunk] = torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)
        return phi_all

    def evaluate_angular_flux(self, x, y, z):
        N_pts = x.shape[0]
        n_ang = self.n_eval_angles
        chunk = 2000
        psi_all = torch.empty(N_pts, n_ang, device=device, dtype=torch.float32)
        autocast_ctx = self._amp_ctx()
        with torch.no_grad():
            with autocast_ctx:
                for i in range(0, N_pts, chunk):
                    x_c = x[i:i + chunk]
                    y_c = y[i:i + chunk]
                    z_c = z[i:i + chunk]
                    n_c = x_c.shape[0]
                    x_rep = x_c.repeat_interleave(n_ang)
                    y_rep = y_c.repeat_interleave(n_ang)
                    z_rep = z_c.repeat_interleave(n_ang)
                    mu_x_rep = self.mu_eval_x.repeat(n_c)
                    mu_y_rep = self.mu_eval_y.repeat(n_c)
                    mu_z_rep = self.mu_eval_z.repeat(n_c)
                    psi = self.model(x_rep, y_rep, z_rep, mu_x_rep, mu_y_rep, mu_z_rep)
                    psi_all[i:i + chunk] = psi.reshape(n_c, n_ang)
        return psi_all

    def compute_leakage(self):
        autocast_ctx = self._amp_ctx()
        with torch.no_grad():
            with autocast_ctx:
                leak = 0.0
                n = 10000
                eval_chunk = 500

                def _boundary_leak(x_s, y_s, z_s, mu_x_out, mu_y_out, mu_z_out, w_out, axis):
                    n_pts = x_s.shape[0]
                    n_ang = mu_x_out.shape[0]
                    local_leak = 0.0
                    for i in range(0, n_pts, eval_chunk):
                        x_c = x_s[i:i + eval_chunk]
                        y_c = y_s[i:i + eval_chunk]
                        z_c = z_s[i:i + eval_chunk]
                        n_c = x_c.shape[0]
                        x_rep = x_c.repeat_interleave(n_ang)
                        y_rep = y_c.repeat_interleave(n_ang)
                        z_rep = z_c.repeat_interleave(n_ang)
                        mx_rep = mu_x_out.repeat(n_c)
                        my_rep = mu_y_out.repeat(n_c)
                        mz_rep = mu_z_out.repeat(n_c)
                        psi = self.model(x_rep, y_rep, z_rep, mx_rep, my_rep, mz_rep)
                        psi_mat = psi.reshape(n_c, n_ang)
                        if axis == 'x':
                            local_leak += (torch.abs(mu_x_out) * w_out * psi_mat).sum().item()
                        elif axis == 'y':
                            local_leak += (torch.abs(mu_y_out) * w_out * psi_mat).sum().item()
                        else:
                            local_leak += (torch.abs(mu_z_out) * w_out * psi_mat).sum().item()
                    return local_leak

                if self.args.bc_left == 'V':
                    x0 = torch.zeros(n, device=device)
                    y0 = torch.rand(n, device=device) * self.y_end
                    z0 = torch.rand(n, device=device) * self.z_end
                    mask = self.mu_eval_x < 0
                    if mask.any():
                        leak += _boundary_leak(x0, y0, z0, self.mu_eval_x[mask], self.mu_eval_y[mask],
                                                self.mu_eval_z[mask], self.w_eval[mask], 'x') * (self.y_end * self.z_end / n)

                if self.args.bc_right == 'V':
                    x1 = torch.full((n,), self.x_end, device=device)
                    y1 = torch.rand(n, device=device) * self.y_end
                    z1 = torch.rand(n, device=device) * self.z_end
                    mask = self.mu_eval_x > 0
                    if mask.any():
                        leak += _boundary_leak(x1, y1, z1, self.mu_eval_x[mask], self.mu_eval_y[mask],
                                                self.mu_eval_z[mask], self.w_eval[mask], 'x') * (self.y_end * self.z_end / n)

                if self.args.bc_bottom == 'V':
                    x0 = torch.rand(n, device=device) * self.x_end
                    y0 = torch.zeros(n, device=device)
                    z0 = torch.rand(n, device=device) * self.z_end
                    mask = self.mu_eval_y < 0
                    if mask.any():
                        leak += _boundary_leak(x0, y0, z0, self.mu_eval_x[mask], self.mu_eval_y[mask],
                                                self.mu_eval_z[mask], self.w_eval[mask], 'y') * (self.x_end * self.z_end / n)

                if self.args.bc_top == 'V':
                    x1 = torch.rand(n, device=device) * self.x_end
                    y1 = torch.full((n,), self.y_end, device=device)
                    z1 = torch.rand(n, device=device) * self.z_end
                    mask = self.mu_eval_y > 0
                    if mask.any():
                        leak += _boundary_leak(x1, y1, z1, self.mu_eval_x[mask], self.mu_eval_y[mask],
                                                self.mu_eval_z[mask], self.w_eval[mask], 'y') * (self.x_end * self.z_end / n)

                if self.args.bc_front == 'V':
                    x0 = torch.rand(n, device=device) * self.x_end
                    y0 = torch.rand(n, device=device) * self.y_end
                    z0 = torch.zeros(n, device=device)
                    mask = self.mu_eval_z < 0
                    if mask.any():
                        leak += _boundary_leak(x0, y0, z0, self.mu_eval_x[mask], self.mu_eval_y[mask],
                                                self.mu_eval_z[mask], self.w_eval[mask], 'z') * (self.x_end * self.y_end / n)

                if self.args.bc_back == 'V':
                    x1 = torch.rand(n, device=device) * self.x_end
                    y1 = torch.rand(n, device=device) * self.y_end
                    z1 = torch.full((n,), self.z_end, device=device)
                    mask = self.mu_eval_z > 0
                    if mask.any():
                        leak += _boundary_leak(x1, y1, z1, self.mu_eval_x[mask], self.mu_eval_y[mask],
                                                self.mu_eval_z[mask], self.w_eval[mask], 'z') * (self.x_end * self.y_end / n)

                return leak

    def compute_normalization_loss(self):
        """Optional absolute mean-flux constraint for soft-baseline ablations."""
        if self.args.w_norm == 0:
            return torch.tensor(0.0, device=device)
        n = min(256, self.args.n_interior)
        x = torch.rand(n, device=device) * self.x_end
        y = torch.rand(n, device=device) * self.y_end
        z = torch.rand(n, device=device) * self.z_end
        na = self.n_angles
        psi = self.model(x.repeat_interleave(na), y.repeat_interleave(na),
                         z.repeat_interleave(na), self.mu_x.repeat(n),
                         self.mu_y.repeat(n), self.mu_z.repeat(n))
        phi = (psi.reshape(n, na) * self.w.unsqueeze(0)).sum(dim=1)
        return (phi.mean() - 1.0) ** 2

    def inner_training(self, outer_iter):
        # ============================================================
        # LR 调度策略：
        #   外迭代层面：初始学习率从 base_lr(1e-3) 线性衰减到 base_lr*0.1(1e-4)，
        #               跨越 n_outer_iters 个外迭代。
        #   内迭代层面：从当前外迭代的初始学习率线性衰减到其 0.1 倍。
        # ============================================================
        END_FACTOR = 0.1
        n_outer = self.args.n_outer_iters

        lr_start_outer = self.base_lr                       # 1e-3
        lr_end_outer   = self.base_lr * END_FACTOR           # 1e-4

        if n_outer > 1:
            current_start_lr = lr_start_outer + (lr_end_outer - lr_start_outer) * outer_iter / (n_outer - 1)
        else:
            current_start_lr = lr_start_outer

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = current_start_lr

        if self.rank == 0:
            print(f"\n [LR] Outer {outer_iter+1}: start_lr={current_start_lr:.4e}, "
                  f"end_lr={current_start_lr * END_FACTOR:.4e}")

        print(f"\n --- Inner Iteration (Outer {outer_iter + 1}) ---")
        current_lr = self.optimizer.param_groups[0]['lr']
        print(f" [LR] Initial lr = {current_lr:.3e}")

        inner_hist = {
            'epoch': [], 'loss': [], 'loss_pde': [], 'loss_bc': [],
            'loss_if': [], 'loss_norm': [], 'phi_mean': [], 'lr': []
        }

        # 单一 LinearLR 调度器：从 current_start_lr 线性衰减到 current_start_lr * END_FACTOR
        main_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=1.0, end_factor=END_FACTOR,
            total_iters=self.args.inner_epochs
        )

        autocast_ctx = self._amp_ctx()

        for epoch in range(self.args.inner_epochs):
            t_epoch = time.perf_counter()


            if outer_iter == 0:
                eps_t = min(1.0, epoch / 1000)
            else:
                eps_t = 1.0                                                # 后续外迭代直接完整输运

            # zero_grad 提前，清理 k_eff 残留梯度
            self.optimizer.zero_grad()
            if self.k_eff.grad is not None:
                self.k_eff.grad.zero_()

            x, y, z = self.sample_interior()

            # ===== PDE loss：每个 chunk 内部完成 backward，返回标量用于日志 =====
            loss_pde_val = 0.0
            phi_mean_val = 0.0
            with autocast_ctx:
                if getattr(self.args, 'pde_chunk_size', 0) > 0:
                    loss_pde_val, phi_mean_val = self.compute_pde_loss_fixed_source_chunked(
                        x, y, z, self.args.pde_chunk_size,eps_t
                    )
                else:
                    # 非 chunk 模式占位（建议始终启用 chunk）
                    loss_pde_val = 0.0
                    phi_mean_val = 0.0

            # ===== Aux loss（BC / IF）：追加梯度到 PDE 已累加的梯度上 =====
            with autocast_ctx:
                loss_bc = self.compute_bc_loss()
                loss_if = self.compute_interface_loss()
                loss_norm = self.compute_normalization_loss()

                if self.is_hard:
                    w_bc, w_if = 0.0, 0.0
                else:
                    w_bc, w_if = self.args.w_bc, self.args.w_if

                loss_aux = w_bc * loss_bc + w_if * loss_if
                balance = 1.0
                if self.args.adaptive_balance and not self.is_hard:
                    balance_t = torch.clamp(
                        torch.as_tensor(loss_pde_val, device=device) /
                        (loss_aux.detach() + 1e-12), min=0.01, max=100.0)
                    loss_aux = balance_t * loss_aux
                    balance = float(balance_t.detach())
                    w_bc *= balance
                    w_if *= balance
                loss_aux = loss_aux + self.args.w_norm * loss_norm

            if loss_aux.requires_grad:
                if self.scaler is not None:
                    self.scaler.scale(loss_aux).backward()
                else:
                    loss_aux.backward()

            # ===== 【关键优化】数据并行：梯度扁平化后单次 all_reduce =====
            # 每 epoch 所有 chunk 与 aux loss 反传完成后，统一做一次扁平化通信。
            # fp16 下梯度为 scaled 梯度，平均与 unscale 均为线性操作，次序可交换。
            sync_grads_flat(self.model, self.world_size)

            # ===== 统一梯度裁剪与参数更新 =====
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            main_scheduler.step()

            current_lr = self.optimizer.param_groups[0]['lr']

            loss_bc_val = loss_bc.item() if isinstance(loss_bc, torch.Tensor) else loss_bc
            loss_if_val = loss_if.item() if isinstance(loss_if, torch.Tensor) else loss_if
            loss_norm_val = loss_norm.item()

            # 分布式 all_reduce 日志值
            loss_vals = torch.tensor([
                loss_pde_val, loss_norm_val, loss_bc_val, loss_if_val, phi_mean_val
            ], device=device)

            if self.world_size > 1:
                dist.all_reduce(loss_vals, op=dist.ReduceOp.SUM)
                loss_vals /= self.world_size

            loss_pde_val, loss_norm_val, loss_bc_val, loss_if_val, phi_mean_val = loss_vals.tolist()

            dt_epoch = time.perf_counter() - t_epoch

            if epoch % self.args.inner_log_freq == 0 or epoch == self.args.inner_epochs - 1:
                total_display = loss_pde_val + w_bc * loss_bc_val + w_if * loss_if_val
                inner_hist['epoch'].append(epoch)
                inner_hist['loss'].append(total_display)
                inner_hist['loss_pde'].append(loss_pde_val)
                inner_hist['loss_bc'].append(loss_bc_val)
                inner_hist['loss_if'].append(loss_if_val)
                inner_hist['loss_norm'].append(loss_norm_val)
                inner_hist['phi_mean'].append(phi_mean_val)
                inner_hist['lr'].append(current_lr)

                if self.rank == 0:
                    print(f" inner ep:{epoch:4d} | lr:{current_lr:.3e} | "
                          f"loss:{total_display:.3e} | pde:{loss_pde_val:.3e} | "
                          f"bc:{loss_bc_val:.3e} | if:{loss_if_val:.3e} | "
                          f"norm:{loss_norm_val:.3e} | phi_mean:{phi_mean_val:.4f} | "
                          f"{dt_epoch*1e3:.0f}ms")

                #self.plot_pde_residual_map(
                #    outer_iter, epoch + 1,
                #    getattr(self, '_save_dir', self.args.save_dir))


        self.inner_history.append(inner_hist)
        return inner_hist

    def outer_iteration(self, save_dir):
        self._save_dir = save_dir
        if self.rank == 0:
            amp_str = {torch.bfloat16: 'bf16', torch.float16: 'fp16'}.get(self.amp_dtype, 'fp32')
            print(f"\n{'='*70}")
            print(f" 3D 8-Region Source Iteration | Regions: {self.n_regions}")
            print(f" BC mode: {self.args.bc_mode}")
            print(f" Angle: 3D Product Quadrature ({self.n_angles} angles, full sphere)")
            print(f" AMP: {amp_str} | phi_old source: "
                  f"{'net (previous iterate)' if getattr(self.args, 'phi_old_from_net', False) else 'grid 50^3 interp'}")
            print(f" sigma_t={self.args.sigma_t} | sigma_s={self.args.sigma_s} | nu_sigma_f={self.args.nu_sigma_f}")
            print(f" k_eff init: {self.k_eff.item():.5f}")
            print(f" Outer iters: {self.args.n_outer_iters} | Inner epochs: {self.args.inner_epochs}")
            print(f"{'='*70}\n")

        nx, ny, nz = self.nx_grid, self.ny_grid, self.nz_grid
        x_eval = torch.linspace(0, self.x_end, nx, device=device)
        y_eval = torch.linspace(0, self.y_end, ny, device=device)
        z_eval = torch.linspace(0, self.z_end, nz, device=device)
        X, Y, Z = torch.meshgrid(x_eval, y_eval, z_eval, indexing='ij')
        x_flat = X.reshape(-1)
        y_flat = Y.reshape(-1)
        z_flat = Z.reshape(-1)
        dx = self.x_end / (nx - 1)
        dy = self.y_end / (ny - 1)
        dz = self.z_end / (nz - 1)
        dV = dx * dy * dz

        wx = torch.ones(nx, device=device); wx[0] = 0.5; wx[-1] = 0.5
        wy = torch.ones(ny, device=device); wy[0] = 0.5; wy[-1] = 0.5
        wz = torch.ones(nz, device=device); wz[0] = 0.5; wz[-1] = 0.5
        W_trapz = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]

        for outer_iter in range(self.start_outer, self.args.n_outer_iters):
            if self.rank == 0:
                print(f"\n{'='*70}")
                print(f" OUTER ITERATION {outer_iter + 1}/{self.args.n_outer_iters}"
                      + (f" (resumed from {self.start_outer})"
                         if self.start_outer > 0 else ""))
                print(f" k_eff = {self.k_eff.item():.6f}")
                print(f"{'='*70}")

            self.inner_training(outer_iter)

            with torch.no_grad():
                phi_new = self.evaluate_scalar_flux(x_flat, y_flat, z_flat).reshape(nx, ny, nz)
                phi_new_nonneg = torch.clamp(phi_new, min=0.0)
                phi_mean = phi_new_nonneg.mean()
                if phi_mean > 1e-12:
                    phi_norm = phi_new_nonneg / phi_mean
                else:
                    phi_norm = phi_new_nonneg

                rid = self.region_idx(x_flat, y_flat, z_flat).reshape(nx, ny, nz)

                production = torch.sum(self.nu_sigma_f[rid] * phi_new_nonneg * W_trapz) * dV
                absorption = torch.sum(self.sigma_a[rid] * phi_new_nonneg * W_trapz) * dV

                leak = self.compute_leakage()
                total_loss_val = absorption.item() + leak

                k_new = self.k_eff.item()
                if total_loss_val > 1e-12:
                    k_new = production.item() / total_loss_val

                self.k_eff = torch.tensor(
                    (1 - self.args.keff_damping) * self.k_eff.item() + self.args.keff_damping * k_new,
                    dtype=torch.float32, device=device
                )
                if self.world_size > 1:
                    dist.broadcast(self.k_eff, src=0)

                delta_phi_val = torch.mean((phi_norm - self.phi_old) ** 2).item()
                self.phi_old = phi_norm.detach()

                # ===== 更新"上一轮网络"固定源（--phi_old_from_net）=====
                if getattr(self.args, 'phi_old_from_net', False):
                    if self.model_old is None:
                        self.model_old = copy.deepcopy(self.model_raw).to(device)
                        for p in self.model_old.parameters():
                            p.requires_grad_(False)
                        self.model_old.eval()
                    else:
                        self.model_old.load_state_dict(self.model_raw.state_dict())
                    # 全局归一化尺度（各 rank 模型同步、评估确定性，天然一致）
                    self.phi_old_scale = max(phi_mean.item(), 1e-12)

                self.outer_history.append({
                    'outer_iter': outer_iter + 1,
                    'k_eff': self.k_eff.item(),
                    'k_new': k_new,
                    'production': production.item(),
                    'absorption': absorption.item(),
                    'leakage': leak,
                    'phi_mean_raw': phi_mean.item(),
                    'delta_phi': delta_phi_val,
                })
                if self.rank == 0:
                    print(f"\n [OUTER {outer_iter+1} SUMMARY]")
                    print(f" k_eff = {self.k_eff.item():.6f} (k_new = {k_new:.6f})")
                    print(f" production= {production.item():.6e}")
                    print(f" absorption= {absorption.item():.6e}")
                    print(f" leakage = {leak:.6e}")
                    print(f" phi_mean = {phi_mean.item():.6e}")
                    print(f" delta_phi = {delta_phi_val:.6e}")

                self.plot_comparison(outer_iter, save_dir)
                case_name = f"3d_v8_{self.args.bc_mode}_seed{self.args.seed}_method_iterative_{self.args.vacuum_mode}_SN{self.args.sn_order}"
                self.save_history(save_dir, case_name)
                if self.rank == 0:
                    ckpt_path = os.path.join(save_dir, f"{case_name}_outer_{outer_iter+1}.pt")
                    self.save_checkpoint(ckpt_path, outer_iter + 1)

                # 所有 rank 统一判断收敛；
                # k_eff 已 broadcast、phi_old 各 rank 一致，判据天然一致。
                # ★ 修复：断点续训且 history npz 未回读成功时，outer_history 可能
                #    不足 2 条，直接取 [-2] 会 IndexError；长度不足则跳过本轮判断。
                if outer_iter > 0 and len(self.outer_history) >= 2:
                    prev = self.outer_history[-2]
                    curr = self.outer_history[-1]
                    dk = abs(curr['k_eff'] - prev['k_eff'])
                    dphi = curr['delta_phi']
                    if dk < self.args.keff_tol and dphi < self.args.phi_tol:
                        if self.rank == 0:
                            print(f"\n [CONVERGED] dk={dk:.3e}, dphi={dphi:.3e}")
                        break

        if self.rank == 0:
            print(f"\n{'='*70}")
            print(f" Source Iteration Completed. Final k_eff = {self.k_eff.item():.6f}")
            print(f"{'='*70}")

    def plot_comparison(self, outer_iter, save_dir):
        if self.rank != 0 or self.ref_data is None:
            return
        with torch.no_grad():
            # PINN 输出按 meshgrid('ij') 为 (nx, ny, nz)
            phi_pinn = self.evaluate_scalar_flux(
                self.ref_X_flat, self.ref_Y_flat, self.ref_Z_flat
            ).reshape(len(self.ref_x), len(self.ref_y), len(self.ref_z))

            phi_pinn_mean = phi_pinn.mean()
            phi_pinn_norm = phi_pinn / phi_pinn_mean if phi_pinn_mean > 1e-12 else phi_pinn

            # OpenMC 参考数据为 (nz, ny, nx)
            phi_openmc = self.ref_phi
            phi_openmc_mean = phi_openmc.mean()
            phi_openmc_norm = phi_openmc / phi_openmc_mean if phi_openmc_mean > 1e-12 else phi_openmc

            ix_mid = len(self.ref_x) // 2
            iy_mid = len(self.ref_y) // 2
            iz_mid = len(self.ref_z) // 2

            fig, axes = plt.subplots(2, 3, figsize=(18, 10))

            # ---------- XY 平面 (z = mid) ----------
            im00 = axes[0, 0].imshow(
                phi_pinn_norm[:, :, iz_mid].cpu().numpy().T, origin='lower', cmap='viridis'
            )
            axes[0, 0].set_title('PINN XY (z=mid)')
            fig.colorbar(im00, ax=axes[0, 0])

            im01 = axes[0, 1].imshow(
                phi_openmc_norm[iz_mid, :, :].cpu().numpy(), origin='lower', cmap='viridis'
            )
            axes[0, 1].set_title('Ref XY (z=mid)')
            fig.colorbar(im01, ax=axes[0, 1])

            err_xy = torch.abs(
                phi_pinn_norm[:, :, iz_mid].T - phi_openmc_norm[iz_mid, :, :]
            ) / (phi_openmc_norm[iz_mid, :, :] + 1e-12)
            im02 = axes[0, 2].imshow(
                err_xy.cpu().numpy(), origin='lower', cmap='hot_r', vmax=0.5
            )
            axes[0, 2].set_title(f'Err XY (max={err_xy.max():.3f})')
            fig.colorbar(im02, ax=axes[0, 2])

            # ---------- XZ 平面 (y = mid) ----------
            im10 = axes[1, 0].imshow(
                phi_pinn_norm[:, iy_mid, :].cpu().numpy().T, origin='lower', cmap='viridis'
            )
            axes[1, 0].set_title('PINN XZ (y=mid)')
            fig.colorbar(im10, ax=axes[1, 0])

            im11 = axes[1, 1].imshow(
                phi_openmc_norm[:, iy_mid, :].cpu().numpy(), origin='lower', cmap='viridis'
            )
            axes[1, 1].set_title('Ref XZ (y=mid)')
            fig.colorbar(im11, ax=axes[1, 1])

            err_xz = torch.abs(
                phi_pinn_norm[:, iy_mid, :].T - phi_openmc_norm[:, iy_mid, :]
            ) / (phi_openmc_norm[:, iy_mid, :] + 1e-12)
            im12 = axes[1, 2].imshow(
                err_xz.cpu().numpy(), origin='lower', cmap='hot_r', vmax=0.5
            )
            axes[1, 2].set_title(f'Err XZ (max={err_xz.max():.3f})')
            fig.colorbar(im12, ax=axes[1, 2])

            plt.suptitle(f'Outer {outer_iter+1}, k_eff={self.k_eff.item():.5f}', fontsize=14)
            plt.tight_layout()
            plot_path = (f"{save_dir}/hard_comparison_outer_{outer_iter+1}.png" if self.is_hard
                         else f"{save_dir}/soft_comparison_outer_{outer_iter+1}.png")
            plt.savefig(plot_path, dpi=150)
            plt.close(fig)
            print(f" [PLOT] Saved comparison plot to {plot_path}")

    def save_reference(self, filepath):
        if self.rank != 0:
            return
        with torch.no_grad():
            nx, ny, nz = 50, 50, 50
            x_eval = torch.linspace(0, self.x_end, nx, device=device)
            y_eval = torch.linspace(0, self.y_end, ny, device=device)
            z_eval = torch.linspace(0, self.z_end, nz, device=device)
            X, Y, Z = torch.meshgrid(x_eval, y_eval, z_eval, indexing='ij')
            x_flat = X.reshape(-1)
            y_flat = Y.reshape(-1)
            z_flat = Z.reshape(-1)
            psi_eval = self.evaluate_angular_flux(x_flat, y_flat, z_flat)
            psi_eval = psi_eval.reshape(nx, ny, nz, self.n_eval_angles)
            phi_eval = torch.sum(psi_eval * self.w_eval.unsqueeze(0).unsqueeze(0).unsqueeze(0), dim=3)
            phi_eval = phi_eval / phi_eval.mean()
            np.savez(filepath,
                     x=x_eval.cpu().numpy(), y=y_eval.cpu().numpy(), z=z_eval.cpu().numpy(),
                     scalar_flux=phi_eval.cpu().numpy(), angular_flux=psi_eval.cpu().numpy(),
                     mu_x=self.mu_eval_x.cpu().numpy(), mu_y=self.mu_eval_y.cpu().numpy(),
                     mu_z=self.mu_eval_z.cpu().numpy(), w=self.w_eval.cpu().numpy(),
                     keff=self.k_eff.item(),
                     interfaces_x=np.array(self.args.interfaces_x),
                     interfaces_y=np.array(self.args.interfaces_y),
                     interfaces_z=np.array(self.args.interfaces_z),
                     sigma_t=np.array(self.args.sigma_t), sigma_s=np.array(self.args.sigma_s),
                     nu_sigma_f=np.array(self.args.nu_sigma_f))
            print(f"\n Reference saved: {filepath}")

    # ============================================================
    # 断点续训
    # ============================================================
    def _resume_from_ckpt(self, ckpt_path):
        """从 checkpoint 恢复训练状态（所有 rank 各自加载同一文件，参数天然一致）。

        恢复内容：模型/优化器/scaler 状态、k_eff、phi_old、外迭代起点、
        outer_history（从 save_dir 中的 npz 回读）、model_old（若 phi_old_from_net）。
        注意：续训后采样 RNG 序列与不间断运行不同（随机性来源不变，统计等价）。
        """
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f'[RESUME] checkpoint not found: {ckpt_path}')
        ckpt = torch.load(ckpt_path, map_location=device)

        self.model_raw.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if self.scaler is not None and ckpt.get('scaler_state_dict') is not None:
            self.scaler.load_state_dict(ckpt['scaler_state_dict'])
        self.k_eff = torch.tensor(float(ckpt['k_eff']),
                                  dtype=torch.float32, device=device)
        self.phi_old = torch.tensor(np.asarray(ckpt['phi_old']),
                                    dtype=torch.float32, device=device).detach()

        # ===== 网格尺寸不一致时：将 ckpt 的 phi_old 三线性重采样到当前网格 =====
        # 旧 ckpt 可能由不同 nx_grid/ny_grid/nz_grid 的运行保存（例如 50^3 vs 当前 30^3）。
        # 两者覆盖同一物理域 [0,x_end]x[0,y_end]x[0,z_end]，直接加载会导致
        # (1) delta_phi 计算形状不匹配而崩溃；
        # (2) _interp_phi_old 用当前坐标轴索引旧数组角落，物理错误。
        target_shape = (self.nx_grid, self.ny_grid, self.nz_grid)
        if tuple(self.phi_old.shape) != target_shape:
            old_shape = tuple(self.phi_old.shape)
            self.phi_old = F.interpolate(
                self.phi_old[None, None],          # (1,1,D,H,W)
                size=target_shape,
                mode='trilinear',
                align_corners=True                 # 两端点均对应物理边界
            )[0, 0].detach()
            if self.rank == 0:
                print(f' [RESUME][WARN] phi_old grid mismatch: ckpt {old_shape} '
                      f'-> current {target_shape}, trilinear resampled.')

        self.start_outer = int(ckpt['outer_iter'])

        # 上一轮网络（固定源）：用 ckpt 模型重建，并恢复归一化尺度
        if getattr(self.args, 'phi_old_from_net', False):
            self.model_old = copy.deepcopy(self.model_raw).to(device)
            for p in self.model_old.parameters():
                p.requires_grad_(False)
            self.model_old.eval()
            if 'phi_old_scale' in ckpt:
                self.phi_old_scale = float(ckpt['phi_old_scale'])
            else:
                # 旧 ckpt 未存 scale：用 model_old 在网格上重估通量均值
                with torch.no_grad():
                    X, Y, Z = torch.meshgrid(self.x_grid, self.y_grid,
                                             self.z_grid, indexing='ij')
                    xf, yf, zf = (X.reshape(-1), Y.reshape(-1), Z.reshape(-1))
                    n_ang = self.w.shape[0]
                    tot, cnt = 0.0, 0
                    chunk = 4000
                    for i in range(0, xf.shape[0], chunk):
                        xc, yc, zc = xf[i:i + chunk], yf[i:i + chunk], zf[i:i + chunk]
                        n_c = xc.shape[0]
                        psi = self.model_old(
                            xc.repeat_interleave(n_ang), yc.repeat_interleave(n_ang),
                            zc.repeat_interleave(n_ang),
                            self.mu_x.repeat(n_c), self.mu_y.repeat(n_c),
                            self.mu_z.repeat(n_c))
                        tot += torch.sum(psi.reshape(n_c, n_ang)
                                         * self.w.unsqueeze(0)).item()
                        cnt += n_c
                    self.phi_old_scale = max(tot / max(cnt, 1), 1e-12)
                if self.rank == 0:
                    print(f' [RESUME] phi_old_scale recomputed: '
                          f'{self.phi_old_scale:.6e}')

        # outer_history 从 save_dir 的 npz 回读（保证收敛判据与画图连续）
        case_name = (f"3d_v8_{self.args.bc_mode}_seed{self.args.seed}"
                     f"_method_iterative_{self.args.vacuum_mode}"
                     f"_SN{self.args.sn_order}")
        hist_path = os.path.join(self.args.save_dir, case_name,
                                 f"{case_name}_outer_history.npz")
        if os.path.exists(hist_path):
            h = np.load(hist_path)
            n_rec = len(h['outer_iter'])
            self.outer_history = [
                {k: (int(h[k][i]) if k == 'outer_iter' else float(h[k][i]))
                 for k in h.files}
                for i in range(n_rec)]
            # 只保留 <= start_outer 的记录（防止 ckpt 与 history 不一致）
            self.outer_history = [r for r in self.outer_history
                                  if r['outer_iter'] <= self.start_outer]
            if self.rank == 0:
                print(f' [RESUME] outer_history restored: '
                      f'{len(self.outer_history)} records')
        else:
            if self.rank == 0:
                print(f' [RESUME][WARN] history npz not found: {hist_path}\n'
                      f'                outer_history 从空开始（收敛判据首轮跳过）')

        if self.rank == 0:
            print(f"\n [RESUME] loaded: {ckpt_path}")
            print(f"          start_outer={self.start_outer}, "
                  f"k_eff={self.k_eff.item():.6f}, "
                  f"phi_old mean={self.phi_old.mean().item():.4f}")

    def save_checkpoint(self, filepath, outer_iter):
        if self.rank != 0:
            return
        ckpt = {
            'outer_iter': outer_iter,
            # 统一用 model_raw：torch.compile 包裹后 state_dict 键会带 _orig_mod 前缀
            'model_state_dict': self.model_raw.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'k_eff': self.k_eff.item(),
            'phi_old': self.phi_old.cpu().numpy(),
            'phi_old_scale': self.phi_old_scale,
            'args': vars(self.args),
            'scaler_state_dict': self.scaler.state_dict() if self.scaler is not None else None,
        }
        torch.save(ckpt, filepath)
        print(f" Checkpoint saved: {filepath}")

    def save_history(self, save_dir, case_name):
        if self.rank != 0:
            return
        os.makedirs(save_dir, exist_ok=True)
        np.savez(
            os.path.join(save_dir, f"{case_name}_outer_history.npz"),
            outer_iter=np.array([h['outer_iter'] for h in self.outer_history]),
            k_eff=np.array([h['k_eff'] for h in self.outer_history]),
            k_new=np.array([h['k_new'] for h in self.outer_history]),
            production=np.array([h['production'] for h in self.outer_history]),
            absorption=np.array([h['absorption'] for h in self.outer_history]),
            leakage=np.array([h['leakage'] for h in self.outer_history]),
            phi_mean_raw=np.array([h['phi_mean_raw'] for h in self.outer_history]),
            delta_phi=np.array([h['delta_phi'] for h in self.outer_history])
        )
        if self.inner_history:
            last_inner = self.inner_history[-1]
            np.savez(
                os.path.join(save_dir, f"{case_name}_inner_history.npz"),
                epoch=np.array(last_inner['epoch']),
                loss=np.array(last_inner['loss']),
                loss_pde=np.array(last_inner['loss_pde']),
                loss_bc=np.array(last_inner['loss_bc']),
                loss_if=np.array(last_inner['loss_if']),
                loss_norm=np.array(last_inner['loss_norm']),
                phi_mean=np.array(last_inner['phi_mean']),
                lr=np.array(last_inner['lr'])
            )
        print(f" History saved: {save_dir}")

    def verify_hard_constraints(self, n_check=5000):
        """全面检查硬约束：界面连续性 + 所有真空边界 + 所有反射边界 + 棱 + 角点"""
        if not self.is_hard or self.rank != 0:
            return

        print("\n" + "=" * 70)
        print(" HARD CONSTRAINT VERIFICATION (3D) — COMPREHENSIVE")
        print("=" * 70)

        eps = 1e-7
        all_pass = True
        tol_interface = 1e-3
        tol_vacuum = 1e-4
        tol_reflect = 1e-3
        margin = 3 * self.model.delta
        n_ang = self.n_eval_angles

        autocast_ctx = self._amp_ctx()

        with torch.no_grad():
            with autocast_ctx:
                # ============================================================
                # 1. 界面连续性检查
                # ============================================================
                print("\n --- 1. Interface Continuity ---")
                n_ang_if = min(n_ang, 16)

                for xi in self.interfaces_x:
                    x_s = torch.full((n_check,), xi, device=device)
                    y_s = torch.rand(n_check, device=device) * self.y_end
                    z_s = torch.rand(n_check, device=device) * self.z_end
                    max_diff = 0.0
                    for ia in range(n_ang_if):
                        mx = self.mu_eval_x[ia:ia+1].expand(n_check)
                        my = self.mu_eval_y[ia:ia+1].expand(n_check)
                        mz = self.mu_eval_z[ia:ia+1].expand(n_check)
                        psi_0 = self.model(x_s - eps, y_s, z_s, mx, my, mz)
                        psi_1 = self.model(x_s + eps, y_s, z_s, mx, my, mz)
                        max_diff = max(max_diff, (psi_0 - psi_1).abs().max().item())
                    status = "PASS" if max_diff < tol_interface else "FAIL"
                    if status == "FAIL": all_pass = False
                    print(f"   x={xi:.3f}: max|Δψ| = {max_diff:.3e}  [{status}]")

                for yi in self.interfaces_y:
                    x_s = torch.rand(n_check, device=device) * self.x_end
                    y_s = torch.full((n_check,), yi, device=device)
                    z_s = torch.rand(n_check, device=device) * self.z_end
                    max_diff = 0.0
                    for ia in range(n_ang_if):
                        mx = self.mu_eval_x[ia:ia+1].expand(n_check)
                        my = self.mu_eval_y[ia:ia+1].expand(n_check)
                        mz = self.mu_eval_z[ia:ia+1].expand(n_check)
                        psi_0 = self.model(x_s, y_s - eps, z_s, mx, my, mz)
                        psi_1 = self.model(x_s, y_s + eps, z_s, mx, my, mz)
                        max_diff = max(max_diff, (psi_0 - psi_1).abs().max().item())
                    status = "PASS" if max_diff < tol_interface else "FAIL"
                    if status == "FAIL": all_pass = False
                    print(f"   y={yi:.3f}: max|Δψ| = {max_diff:.3e}  [{status}]")

                for zi in self.interfaces_z:
                    x_s = torch.rand(n_check, device=device) * self.x_end
                    y_s = torch.rand(n_check, device=device) * self.y_end
                    z_s = torch.full((n_check,), zi, device=device)
                    max_diff = 0.0
                    for ia in range(n_ang_if):
                        mx = self.mu_eval_x[ia:ia+1].expand(n_check)
                        my = self.mu_eval_y[ia:ia+1].expand(n_check)
                        mz = self.mu_eval_z[ia:ia+1].expand(n_check)
                        psi_0 = self.model(x_s, y_s, z_s - eps, mx, my, mz)
                        psi_1 = self.model(x_s, y_s, z_s + eps, mx, my, mz)
                        max_diff = max(max_diff, (psi_0 - psi_1).abs().max().item())
                    status = "PASS" if max_diff < tol_interface else "FAIL"
                    if status == "FAIL": all_pass = False
                    print(f"   z={zi:.3f}: max|Δψ| = {max_diff:.3e}  [{status}]")

                # ============================================================
                # 2. 真空边界检查
                # ============================================================
                print("\n --- 2. Vacuum Boundary (incoming ψ should be 0) ---")

                def _check_vacuum(face_name, x_s, y_s, z_s, mu_mask):
                    nonlocal all_pass
                    if not mu_mask.any(): return
                    n_ang_in = mu_mask.sum().item()
                    x_rep = x_s.repeat_interleave(n_ang_in)
                    y_rep = y_s.repeat_interleave(n_ang_in)
                    z_rep = z_s.repeat_interleave(n_ang_in)
                    mx_rep = self.mu_eval_x[mu_mask].repeat(n_check)
                    my_rep = self.mu_eval_y[mu_mask].repeat(n_check)
                    mz_rep = self.mu_eval_z[mu_mask].repeat(n_check)
                    psi_v = self.model(x_rep, y_rep, z_rep, mx_rep, my_rep, mz_rep)
                    max_psi = psi_v.abs().max().item()
                    status = "PASS" if max_psi < tol_vacuum else "FAIL"
                    if status == "FAIL": all_pass = False
                    print(f"   BC {face_name} (V): max|ψ| = {max_psi:.3e}  [{status}]")

                if self.args.bc_left == 'V':
                    _check_vacuum('Left', torch.zeros(n_check, device=device),
                                  torch.rand(n_check, device=device) * (self.y_end - 2*margin) + margin,
                                  torch.rand(n_check, device=device) * (self.z_end - 2*margin) + margin,
                                  self.mu_eval_x > 0)

                if self.args.bc_right == 'V':
                    _check_vacuum('Right', torch.full((n_check,), self.x_end, device=device),
                                  torch.rand(n_check, device=device) * (self.y_end - 2*margin) + margin,
                                  torch.rand(n_check, device=device) * (self.z_end - 2*margin) + margin,
                                  self.mu_eval_x < 0)

                if self.args.bc_bottom == 'V':
                    _check_vacuum('Bottom', torch.rand(n_check, device=device) * (self.x_end - 2*margin) + margin,
                                  torch.zeros(n_check, device=device),
                                  torch.rand(n_check, device=device) * (self.z_end - 2*margin) + margin,
                                  self.mu_eval_y > 0)

                if self.args.bc_top == 'V':
                    _check_vacuum('Top', torch.rand(n_check, device=device) * (self.x_end - 2*margin) + margin,
                                  torch.full((n_check,), self.y_end, device=device),
                                  torch.rand(n_check, device=device) * (self.z_end - 2*margin) + margin,
                                  self.mu_eval_y < 0)

                if self.args.bc_front == 'V':
                    _check_vacuum('Front', torch.rand(n_check, device=device) * (self.x_end - 2*margin) + margin,
                                  torch.rand(n_check, device=device) * (self.y_end - 2*margin) + margin,
                                  torch.zeros(n_check, device=device),
                                  self.mu_eval_z > 0)

                if self.args.bc_back == 'V':
                    _check_vacuum('Back', torch.rand(n_check, device=device) * (self.x_end - 2*margin) + margin,
                                  torch.rand(n_check, device=device) * (self.y_end - 2*margin) + margin,
                                  torch.full((n_check,), self.z_end, device=device),
                                  self.mu_eval_z < 0)

                # ============================================================
                # 3. 反射边界检查
                # ============================================================
                print("\n --- 3. Reflective Boundary (ψ(μ) should equal ψ(-μ)) ---")

                def _check_reflect(face_name, x_s, y_s, z_s, flip_x, flip_y, flip_z):
                    nonlocal all_pass
                    mx = torch.rand(n_check, device=device) * 1.8 - 0.9
                    my = torch.rand(n_check, device=device) * 1.8 - 0.9
                    mz = torch.rand(n_check, device=device) * 1.8 - 0.9
                    if flip_x: mx = torch.where(mx > 0, mx, -mx + 0.2)
                    if flip_y: my = torch.where(my > 0, my, -my + 0.2)
                    if flip_z: mz = torch.where(mz > 0, mz, -mz + 0.2)
                    norm = torch.sqrt(mx**2 + my**2 + mz**2)
                    mx, my, mz = mx/norm, my/norm, mz/norm

                    psi_p = self.model(x_s, y_s, z_s, mx, my, mz)
                    psi_n = self.model(x_s, y_s, z_s,
                                       -mx if flip_x else mx,
                                       -my if flip_y else my,
                                       -mz if flip_z else mz)
                    max_diff = (psi_p - psi_n).abs().max().item()
                    status = "PASS" if max_diff < tol_reflect else "FAIL"
                    if status == "FAIL": all_pass = False
                    print(f"   BC {face_name} (R): max|Δψ| = {max_diff:.3e}  [{status}]")

                if self.args.bc_left == 'R':
                    _check_reflect('Left', torch.zeros(n_check, device=device),
                                   torch.rand(n_check, device=device) * (self.y_end - 2*margin) + margin,
                                   torch.rand(n_check, device=device) * (self.z_end - 2*margin) + margin,
                                   True, False, False)

                if self.args.bc_right == 'R':
                    _check_reflect('Right', torch.full((n_check,), self.x_end, device=device),
                                   torch.rand(n_check, device=device) * (self.y_end - 2*margin) + margin,
                                   torch.rand(n_check, device=device) * (self.z_end - 2*margin) + margin,
                                   True, False, False)

                if self.args.bc_bottom == 'R':
                    _check_reflect('Bottom', torch.rand(n_check, device=device) * (self.x_end - 2*margin) + margin,
                                   torch.zeros(n_check, device=device),
                                   torch.rand(n_check, device=device) * (self.z_end - 2*margin) + margin,
                                   False, True, False)

                if self.args.bc_top == 'R':
                    _check_reflect('Top', torch.rand(n_check, device=device) * (self.x_end - 2*margin) + margin,
                                   torch.full((n_check,), self.y_end, device=device),
                                   torch.rand(n_check, device=device) * (self.z_end - 2*margin) + margin,
                                   False, True, False)

                if self.args.bc_front == 'R':
                    _check_reflect('Front', torch.rand(n_check, device=device) * (self.x_end - 2*margin) + margin,
                                   torch.rand(n_check, device=device) * (self.y_end - 2*margin) + margin,
                                   torch.zeros(n_check, device=device),
                                   False, False, True)

                if self.args.bc_back == 'R':
                    _check_reflect('Back', torch.rand(n_check, device=device) * (self.x_end - 2*margin) + margin,
                                   torch.rand(n_check, device=device) * (self.y_end - 2*margin) + margin,
                                   torch.full((n_check,), self.z_end, device=device),
                                   False, False, True)

                # ============================================================
                # 4. 棱检查（Edge Checks）
                # ============================================================
                print("\n --- 4. Edge Checks ---")
                bcs = {
                    'left': self.args.bc_left, 'right': self.args.bc_right,
                    'bottom': self.args.bc_bottom, 'top': self.args.bc_top,
                    'front': self.args.bc_front, 'back': self.args.bc_back,
                }
                edge_configs = [
                    (0.0, 0.0, None, "left-bottom"),
                    (0.0, self.y_end, None, "left-top"),
                    (0.0, None, 0.0, "left-front"),
                    (0.0, None, self.z_end, "left-back"),
                    (self.x_end, 0.0, None, "right-bottom"),
                    (self.x_end, self.y_end, None, "right-top"),
                    (self.x_end, None, 0.0, "right-front"),
                    (self.x_end, None, self.z_end, "right-back"),
                    (None, 0.0, 0.0, "bottom-front"),
                    (None, 0.0, self.z_end, "bottom-back"),
                    (None, self.y_end, 0.0, "top-front"),
                    (None, self.y_end, self.z_end, "top-back"),
                ]

                for cx, cy, cz, label in edge_configs:
                    n_e = 200
                    x_e = torch.full((n_e,), cx, device=device) if cx is not None else torch.rand(n_e, device=device) * (self.x_end - 2*margin) + margin
                    y_e = torch.full((n_e,), cy, device=device) if cy is not None else torch.rand(n_e, device=device) * (self.y_end - 2*margin) + margin
                    z_e = torch.full((n_e,), cz, device=device) if cz is not None else torch.rand(n_e, device=device) * (self.z_end - 2*margin) + margin

                    mx_e = torch.rand(n_e, device=device) * 1.8 - 0.9
                    my_e = torch.rand(n_e, device=device) * 1.8 - 0.9
                    mz_e = torch.rand(n_e, device=device) * 1.8 - 0.9
                    norm_e = torch.sqrt(mx_e**2 + my_e**2 + mz_e**2)
                    mx_e, my_e, mz_e = mx_e/norm_e, my_e/norm_e, mz_e/norm_e

                    psi_e = self.model(x_e, y_e, z_e, mx_e, my_e, mz_e)
                    neg = (psi_e < -1e-6).sum().item()
                    status = "PASS" if neg == 0 else "FAIL"
                    if status == "FAIL": all_pass = False

                    parts = label.split('-')
                    ref_dirs = []
                    if 'left' in parts and bcs['left'] == 'R': ref_dirs.append('x')
                    if 'right' in parts and bcs['right'] == 'R': ref_dirs.append('x')
                    if 'bottom' in parts and bcs['bottom'] == 'R': ref_dirs.append('y')
                    if 'top' in parts and bcs['top'] == 'R': ref_dirs.append('y')
                    if 'front' in parts and bcs['front'] == 'R': ref_dirs.append('z')
                    if 'back' in parts and bcs['back'] == 'R': ref_dirs.append('z')

                    if len(ref_dirs) >= 2:
                        mx_m = -mx_e if 'x' in ref_dirs else mx_e
                        my_m = -my_e if 'y' in ref_dirs else my_e
                        mz_m = -mz_e if 'z' in ref_dirs else mz_e
                        psi_m = self.model(x_e, y_e, z_e, mx_m, my_m, mz_m)
                        max_diff = (psi_e - psi_m).abs().max().item()
                        sym_status = "PASS" if max_diff < tol_reflect else "FAIL"
                        if sym_status == "FAIL": all_pass = False
                        print(f"   {label} (R-R): sym_max|Δψ|={max_diff:.3e} [{sym_status}] | neg={neg}/{n_e} [{status}]")
                    else:
                        print(f"   {label}: neg={neg}/{n_e} [{status}]")

                # ============================================================
                # 5. 角点检查
                # ============================================================
                print("\n --- 5. Corner Checks ---")
                corners = [
                    (0.0, 0.0, 0.0, "x=0,y=0,z=0"),
                    (self.x_end, 0.0, 0.0, "x=L,y=0,z=0"),
                    (0.0, self.y_end, 0.0, "x=0,y=L,z=0"),
                    (self.x_end, self.y_end, 0.0, "x=L,y=L,z=0"),
                    (0.0, 0.0, self.z_end, "x=0,y=0,z=L"),
                    (self.x_end, 0.0, self.z_end, "x=L,y=0,z=L"),
                    (0.0, self.y_end, self.z_end, "x=0,y=L,z=L"),
                    (self.x_end, self.y_end, self.z_end, "x=L,y=L,z=L"),
                ]

                for cx, cy, cz, label in corners:
                    # 按点分块评估：角点位于反射面交汇处，会触发 8 组合
                    # 反射（行数 ×8），一次评估可导致高显存占用
                    min_psi, max_psi, neg_count, total = float('inf'), float('-inf'), 0, 0
                    corner_chunk = 250
                    for i0 in range(0, n_check, corner_chunk):
                        nc = min(corner_chunk, n_check - i0)
                        x_s = torch.full((nc,), cx, device=device)
                        y_s = torch.full((nc,), cy, device=device)
                        z_s = torch.full((nc,), cz, device=device)
                        x_s_rep = x_s.repeat_interleave(n_ang)
                        y_s_rep = y_s.repeat_interleave(n_ang)
                        z_s_rep = z_s.repeat_interleave(n_ang)
                        mx_rep = self.mu_eval_x.repeat(nc)
                        my_rep = self.mu_eval_y.repeat(nc)
                        mz_rep = self.mu_eval_z.repeat(nc)
                        psi_corner = self.model(x_s_rep, y_s_rep, z_s_rep, mx_rep, my_rep, mz_rep)
                        min_psi = min(min_psi, psi_corner.min().item())
                        max_psi = max(max_psi, psi_corner.max().item())
                        neg_count += (psi_corner < -1e-6).sum().item()
                        total += psi_corner.numel()
                    status = "PASS" if neg_count == 0 else "FAIL"
                    if status == "FAIL": all_pass = False
                    print(f"   {label}: ψ∈[{min_psi:.3e}, {max_psi:.3e}], neg={neg_count}/{total}  [{status}]")

                # ============================================================
                # 6. 全域非负性检查
                # ============================================================
                print("\n --- 6. Non-negativity Check (global sampling) ---")
                n_global = 10000
                x_g = torch.rand(n_global, device=device) * self.x_end
                y_g = torch.rand(n_global, device=device) * self.y_end
                z_g = torch.rand(n_global, device=device) * self.z_end
                n_ang_check = min(n_ang, 16)
                x_g_rep = x_g.repeat_interleave(n_ang_check)
                y_g_rep = y_g.repeat_interleave(n_ang_check)
                z_g_rep = z_g.repeat_interleave(n_ang_check)
                mx_g = self.mu_eval_x[:n_ang_check].repeat(n_global)
                my_g = self.mu_eval_y[:n_ang_check].repeat(n_global)
                mz_g = self.mu_eval_z[:n_ang_check].repeat(n_global)
                psi_g = self.model(x_g_rep, y_g_rep, z_g_rep, mx_g, my_g, mz_g)
                psi_g = psi_g.reshape(n_global, n_ang_check)
                neg_count = (psi_g < -1e-6).sum().item()
                total = psi_g.numel()
                min_psi = psi_g.min().item()
                status = "PASS" if neg_count == 0 else "WARN"
                if neg_count > total * 0.01:
                    status = "FAIL"
                    all_pass = False
                print(f"   Global: ψ_min = {min_psi:.3e}, neg = {neg_count}/{total} "
                      f"({100*neg_count/total:.2f}%)  [{status}]")

                # ============================================================
                # 总结
                # ============================================================
                print("\n" + "=" * 70)
                if all_pass:
                    print(" ✅ ALL HARD CONSTRAINT CHECKS PASSED")
                else:
                    print(" ❌ SOME HARD CONSTRAINT CHECKS FAILED")
                print("=" * 70 + "\n")

    # ============================================================
    # 诊断：PDE 残差 |R(x)| 空间分布（固定当前网络，密网格评估）
    # ============================================================
    @torch.enable_grad()
    def plot_pde_residual_map(self, outer_iter, epoch, save_dir,
                              grid_n=60, chunk_pts=2000):
        """在 grid_n^3 密网格上评估 PDE 残差（角度 RMS），画 XY/XZ/YZ 中截面。

        - fp32 评估（绕过 autocast），仅一阶导、无 create_graph，显存安全；
        - 源项与训练保持一致（grid 50^3 插值或 model_old），完整输运 eps_t=1；
        - 纯诊断：不累积梯度、不改参数；DDP 下各 rank 同步评估（无集合通信），
          仅 rank 0 出图，避免与训练的 all_reduce 错序。
        """
        was_training = self.model.training
        self.model.eval()

        n_ang = self.n_angles
        gx = torch.linspace(0.0, self.x_end, grid_n, device=device)
        gy = torch.linspace(0.0, self.y_end, grid_n, device=device)
        gz = torch.linspace(0.0, self.z_end, grid_n, device=device)
        X, Y, Z = torch.meshgrid(gx, gy, gz, indexing='ij')
        xf, yf, zf = X.reshape(-1), Y.reshape(-1), Z.reshape(-1)
        N = xf.shape[0]

        res_sq = torch.zeros(N, device=device)
        use_net_source = (getattr(self.args, 'phi_old_from_net', False)
                          and self.model_old is not None)
        k_eff_val = float(self.k_eff.detach())

        for i in range(0, N, chunk_pts):
            x_c, y_c, z_c = xf[i:i+chunk_pts], yf[i:i+chunk_pts], zf[i:i+chunk_pts]
            n_c = x_c.shape[0]

            x_all = x_c.repeat_interleave(n_ang).detach().requires_grad_(True)
            y_all = y_c.repeat_interleave(n_ang).detach().requires_grad_(True)
            z_all = z_c.repeat_interleave(n_ang).detach().requires_grad_(True)
            mu_x_all = self.mu_x.repeat(n_c)
            mu_y_all = self.mu_y.repeat(n_c)
            mu_z_all = self.mu_z.repeat(n_c)

            psi_all = self.model(x_all, y_all, z_all, mu_x_all, mu_y_all, mu_z_all)
            grads = torch.autograd.grad(
                psi_all, [x_all, y_all, z_all],
                grad_outputs=torch.ones_like(psi_all), create_graph=False)
            stream = mu_x_all * grads[0] + mu_y_all * grads[1] + mu_z_all * grads[2]

            with torch.no_grad():
                rid_all = self.region_idx(x_c, y_c, z_c).repeat_interleave(n_ang)
                if use_net_source:
                    psi_old = self.model_old(x_all, y_all, z_all,
                                             mu_x_all, mu_y_all, mu_z_all)
                    phi_old_pts = torch.sum(
                        psi_old.reshape(n_c, n_ang) * self.w.unsqueeze(0), dim=1)
                    phi_old_all = torch.clamp(
                        phi_old_pts, min=0.0).repeat_interleave(n_ang) / self.phi_old_scale
                else:
                    phi_old_all = self._interp_phi_old(x_c, y_c, z_c).repeat_interleave(n_ang)

            source = (self.sigma_s[rid_all]
                      + self.nu_sigma_f[rid_all] / k_eff_val) * phi_old_all / (4.0 * np.pi)
            residual = stream + self.sigma_t[rid_all] * psi_all - source
            res_sq[i:i+n_c] = (residual.reshape(n_c, n_ang) ** 2).mean(dim=1).float()

        res_rms = res_sq.sqrt().reshape(grid_n, grid_n, grid_n)

        if self.rank == 0:
            R = res_rms.detach().cpu().numpy()
            mid = grid_n // 2
            vmax = np.percentile(R, 99.5)
            fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
            for ax, (sl, ttl, xl, yl) in zip(axes, [
                    (R[:, :, mid], 'XY (z=mid)', 'x', 'y'),
                    (R[:, mid, :], 'XZ (y=mid)', 'x', 'z'),
                    (R[mid, :, :], 'YZ (x=mid)', 'y', 'z')]):
                im = ax.imshow(sl.T, origin='lower', cmap='hot', vmin=0, vmax=vmax,
                               extent=[0, self.x_end, 0, self.y_end])
                ax.set_title(f'{ttl}  max={sl.max():.3e}')
                ax.set_xlabel(xl); ax.set_ylabel(yl)
                fig.colorbar(im, ax=ax, shrink=0.8)
            fig.suptitle(f'PDE Residual RMS | Outer {outer_iter+1}, Inner ep {epoch}'
                         f'  (global max={R.max():.3e}, p99.5={vmax:.3e})')
            fig.tight_layout()
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir,
                                f'residual_outer_{outer_iter+1:02d}_ep_{epoch:04d}.png')
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f' [RESID] saved: {path} | global max={R.max():.3e}')

        if was_training:
            self.model.train()
        torch.cuda.empty_cache()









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
        # 【新增】fp32 matmul 走 TF32 路径（Ampere+），等效于免费加速
        torch.set_float32_matmul_precision('high')

    import random
    # 种子拆分：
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

    tag = f"_{args.run_tag}" if args.run_tag else ""
    case_dir = os.path.join(args.save_dir, f"3d_v8_{args.bc_mode}_seed{args.seed}_method_iterative_{args.vacuum_mode}_SN{args.sn_order}{tag}")
    os.makedirs(case_dir, exist_ok=True)
    if rank == 0:
        print(f"\n[SETUP] Case directory: {case_dir}")

    trainer = SourceIterationTrainer3D(args, rank=rank, local_rank=local_rank, world_size=world_size)

    # ② 采样 RNG：按 rank 偏移（各卡采不同的点，配合梯度平均即真数据并行）
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed + rank)
        torch.cuda.manual_seed_all(args.seed + rank)

    trainer.verify_hard_constraints(n_check=500)

    trainer.outer_iteration(case_dir)

    ref_path = os.path.join(case_dir, args.output)
    trainer.save_reference(ref_path)
    case_name = f"3d_v8_{args.bc_mode}_seed{args.seed}_method_iterative"
    trainer.save_history(case_dir, case_name)
    ckpt_path = os.path.join(case_dir, f"{case_name}_final_ckpt.pt")
    trainer.save_checkpoint(ckpt_path, outer_iter=len(trainer.outer_history))

    if rank == 0:
        with open(os.path.join(case_dir, "config.txt"), "w") as f:
            for k, v in sorted(vars(args).items()):
                f.write(f"{k}: {v}\n")
            f.write(f"\ncase_dir: {case_dir}\n")
            if trainer.outer_history:
                f.write(f"final_k_eff: {trainer.outer_history[-1]['k_eff']:.6f}\n")
            else:
                f.write(f"final_k_eff: {trainer.k_eff.item():.6f}\n")
        run_record = {
            'args': vars(args), 'world_size': world_size,
            'wall_seconds': time.perf_counter() - run_started,
            'trainable_parameters': sum(p.numel() for p in trainer.model_raw.parameters() if p.requires_grad),
            'all_parameters': sum(p.numel() for p in trainer.model_raw.parameters()),
            'completed_outer_iterations': len(trainer.outer_history),
            'final_k_eff': trainer.k_eff.item(),
            'peak_gpu_allocated_mib_rank0': torch.cuda.max_memory_allocated(device) / 2**20 if torch.cuda.is_available() else 0.0,
            'torch_version': torch.__version__,
            'gpu_name': torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'CPU',
        }
        with open(os.path.join(case_dir, 'run.json'), 'w', encoding='utf-8') as f:
            json.dump(run_record, f, indent=2)
        print("\n" + "=" * 70)
        print(f" 3D 8-Region PINN Completed | Method: iterative")
        print(f" Directory: {case_dir}")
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

    parser = argparse.ArgumentParser(description='3D 8-Region PINN: 3D SN transport')
    # Geometry
    parser.add_argument('--x_end', type=float, default=1.0)
    parser.add_argument('--y_end', type=float, default=1.0)
    parser.add_argument('--z_end', type=float, default=1.0)
    parser.add_argument('--interfaces_x', type=float, nargs='+', default=[0.5])
    parser.add_argument('--interfaces_y', type=float, nargs='+', default=[0.5])
    parser.add_argument('--interfaces_z', type=float, nargs='+', default=[0.5])
    # Materials
    parser.add_argument('--sigma_t', type=float, nargs='+', default=[1.0, 0.8, 0.8, 1.0, 0.8, 1.0, 1.0, 0.8])
    parser.add_argument('--sigma_s', type=float, nargs='+', default=[0.7, 0.75, 0.75, 0.7, 0.75, 0.7, 0.7, 0.75])
    parser.add_argument('--nu_sigma_f', type=float, nargs='+', default=[0.8, 0.0, 0.0, 0.8, 0.0, 0.8, 0.8, 0.0])
    # Boundary conditions
    parser.add_argument('--bc_left', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_right', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_bottom', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_top', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_front', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_back', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_mode', type=str, default='all_hard_buffer', choices=['all_hard_buffer', 'all_soft'])
    parser.add_argument('--vacuum_mode', type=str, default='char', choices=['char', 'ie'])
    parser.add_argument('--vacuum_indicator', type=str, default='sigmoid', choices=['sigmoid', 'discrete'])
    parser.add_argument('--vacuum_form', choices=['additive', 'multiplicative'], default='additive')
    # k_eff
    parser.add_argument('--keff_init', type=float, default=1.0)
    parser.add_argument('--keff_damping', type=float, default=0.3)
    
    parser.add_argument('--keff_tol', type=float, default=1e-10)
    parser.add_argument('--phi_tol', type=float, default=1e-10)
    # Network（net3d_8region.py：27 节点网络与 8 区域网络共用同一组宽度/深度参数）

    parser.add_argument('--delta', type=float, default=0.05)
    parser.add_argument('--fourier_dim', type=int, default=64)
    parser.add_argument('--n_hidden', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--fourier_sigma', type=float, default=1.0)

    # 【新增】逐网络梯度检查点：激活显存大幅下降，代价约 30% 重算
    parser.add_argument('--use_checkpoint', action=argparse.BooleanOptionalAction, default=True,
                        help='Per-net gradient checkpointing (use_reentrant=False). Default ON.')
    parser.add_argument('--resume', type=str, default='',
                        help='断点续训：指定 checkpoint 路径（如 ..._outer_17.pt）。'
                             '需保持 seed/sn_order/vacuum_mode 等参数与原运行一致，'
                             '并将 --n_outer_iters 设为目标总外迭代数（如 20）。')
    # Optimizer
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--grad_clip', type=float, default=10.0)
    # Sampling
    parser.add_argument('--n_interior', type=int, default=8000)
    parser.add_argument('--n_bc_per_face', type=int, default=500)
    parser.add_argument('--boundary_sample_ratio', type=float, default=0.1)
    parser.add_argument('--interface_sample_ratio', type=float, default=0.1)
    # 【修改】checkpoint+bf16 显存充裕：默认 8000；OOM 降回 6000/4000
    parser.add_argument('--pde_chunk_size', type=int, default=4000, help='PDE chunk size (points). 0=disable')
    # Angles
    # 【修改】默认 level_symmetric：三轴置换对称、矩条件精确（S8=80 方向），
    # 消除 product quadrature 极点畸变导致的系统性角度偏差；旧方案保留为 standard_sn
    parser.add_argument('--angle_method', type=str, default='level_symmetric',
                        choices=['standard_sn', 'level_symmetric'])
    parser.add_argument('--sn_order', type=int, default=4,
                        help='standard_sn: n_angles=sn_order^2 (S8->64); '
                             'level_symmetric: n_angles=N(N+2) (S8->80), N 偶数且 ∈ {2,4,6,8}')
    # Loss weights
    parser.add_argument('--w_bc', type=float, default=200.0)
    parser.add_argument('--w_if', type=float, default=200.0)
    parser.add_argument('--w_norm', type=float, default=0.0)
    parser.add_argument('--adaptive_balance', action='store_true',
                        help='Scale combined BC/interface loss to the PDE loss, clipped to [0.01,100].')
    # Training
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--method', type=str, default='iterative', choices=['iterative'])
    parser.add_argument('--n_outer_iters', type=int, default=20)
    parser.add_argument('--inner_epochs', type=int, default=4000)
    parser.add_argument('--inner_log_freq', type=int, default=500)
    # 混合精度类型：bf16（默认，Ampere+ 免 GradScaler）/ fp16 / fp32
    parser.add_argument('--amp_dtype', type=str, default='bf16', choices=['fp16', 'bf16', 'fp32'],
                        help='AMP dtype. bf16 falls back to fp16 if unsupported.')
    # 固定源表示：开启后用上一轮网络直接评估 φ_old（消除 50^3 网格插值偏差）
    parser.add_argument('--phi_old_from_net', action='store_true',
                        help='Use previous-iterate network (no_grad) as fixed source instead of grid interp.')
    # I/O
    parser.add_argument('--ref_path', type=str, default='../reference_update_20261226/case7_final/case7_openmc_reference.npz')
    parser.add_argument('--plot_freq', type=int, default=1)
    parser.add_argument('--output', type=str, default='output.npz')
    parser.add_argument('--save_dir', type=str, default='case3d_results')
    parser.add_argument('--run_tag', type=str, default='', help='Unique suffix to prevent ablation overwrites')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2001)
    parser.add_argument('--gpus', type=str, default=None,
                        help='Comma-separated GPU IDs, e.g. "0,1,2". Use all if not specified.')

    args = parser.parse_args()

    if 'RANK' not in os.environ:
        nprocs = torch.cuda.device_count() if torch.cuda.is_available() else 1
        mp.spawn(run_worker, args=(args,), nprocs=nprocs, join=True)
    else:
        _run_training(args)

if __name__ == '__main__':
    main()