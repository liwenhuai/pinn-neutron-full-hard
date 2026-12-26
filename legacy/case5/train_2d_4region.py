#!/usr/bin/env python3
"""
train_2d_4region.py - 2D 四区域单群中子输运 PINN
【修改说明】
1. 删除 Adjoint (联合训练) 方法，仅保留 Iterative (源迭代) 方法。
2. 修改 PDE Loss 计算：移除了边界和界面附近的点排除逻辑，对所有域内点计算 PDE 残差。
3. 角度离散从原来的 3D（极角 mu_z + 方位角）改为纯 2D 平面运动模型，
   与 SNreference.py 完全一致：
   - 标准 SN 离散：Gauss-Legendre 求积点映射到 4 个象限
   - 权重和 = 2*pi（而非 4*pi）
   - 源项归一化：Sigma_s*phi/(2*pi), nuSigma_f*phi/(2*pi/k)（而非 4*pi）
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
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
# 纯 2D 平面运动模型角度离散（与 SNreference.py 完全一致）
# ============================================================
def generate_standard_sn_angles_2d_np(sn_order):
    """
    生成标准 2D SN 离散角度和权重（Gauss-Legendre 求积）
    sn_order: 每个象限的角度数（如 sn_order=4 -> S16, sn_order=6 -> S24）
    返回 numpy 数组: mu_x, mu_y, w, phi_a
    """
    # 在 [-1, 1] 上获取 Gauss-Legendre 点和权重
    xi, wi = roots_legendre(sn_order)
    # 映射到第一象限 [0, pi/2]: xi in [-1,1] -> phi in [0, pi/2]
    angles_q1 = (xi + 1) * np.pi / 4
    # 权重变换: dphi = (pi/4) dxi, 故 w = wi * (pi/4)
    weights_q1 = wi * np.pi / 4

    # 四个象限
    all_angles = []
    all_weights = []
    # 象限1: [0, pi/2]
    all_angles.append(angles_q1)
    all_weights.append(weights_q1)
    # 象限2: [pi/2, pi] (x方向反射: phi -> pi - phi)
    all_angles.append(np.pi - angles_q1)
    all_weights.append(weights_q1)
    # 象限3: [pi, 3*pi/2] (中心对称: phi -> pi + phi)
    all_angles.append(np.pi + angles_q1)
    all_weights.append(weights_q1)
    # 象限4: [3*pi/2, 2*pi] (y方向反射: phi -> 2*pi - phi)
    all_angles.append(2 * np.pi - angles_q1)
    all_weights.append(weights_q1)

    # 合并
    phi_a = np.concatenate(all_angles)
    w = np.concatenate(all_weights)
    mu_x = np.cos(phi_a)
    mu_y = np.sin(phi_a)

    # 验证：权重和必须等于 2*pi
    w_sum = w.sum()
    assert abs(w_sum - 2 * np.pi) < 1e-10, f"Weight sum {w_sum} != 2*pi"
    return mu_x, mu_y, w, phi_a

def generate_uniform_angles_2d_np(n_angles):
    """ 均匀采样 2D 角度（备用方法） """
    phi_a = np.linspace(0, 2 * np.pi, n_angles + 1)[:-1] + np.pi / n_angles
    mu_x = np.cos(phi_a)
    mu_y = np.sin(phi_a)
    w = np.full(n_angles, 2 * np.pi / n_angles)
    return mu_x, mu_y, w, phi_a

def generate_sn_angles_2d(sn_order, dev, angle_method='standard_sn'):
    """
    生成 2D 平面运动模型的离散角度和权重（PyTorch 版本）
    """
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

class SourceIterationTrainer2D:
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

        self.sigma_t = torch.tensor(args.sigma_t, dtype=torch.float32, device=device)
        self.sigma_s = torch.tensor(args.sigma_s, dtype=torch.float32, device=device)
        self.nu_sigma_f = torch.tensor(args.nu_sigma_f, dtype=torch.float32, device=device)
        self.sigma_a = self.sigma_t - self.sigma_s

        # === 2D 角度离散（与 SNreference.py 完全一致）===
        self.mu_x, self.mu_y, self.w = generate_sn_angles_2d(
            args.sn_order, device, angle_method=args.angle_method
        )
        self.n_angles = len(self.mu_x)
        self.mu_eval_x, self.mu_eval_y, self.w_eval = self.mu_x, self.mu_y, self.w
        self.n_eval_angles = len(self.mu_eval_x)

        if self.rank == 0:
            print(f" [ANGLES] method={args.angle_method}, sn_order={args.sn_order}, "
                  f"n_angles={self.n_angles}, w_sum={self.w.sum().item():.6f} (2pi={2*np.pi:.6f})")

        self.ref_data = None
        if os.path.exists(args.ref_path):
            if self.rank == 0:
                print(f"[REF] Loading reference data from {args.ref_path}")
            ref_npz = np.load(args.ref_path)
            self.ref_x = torch.tensor(ref_npz['x'], dtype=torch.float32, device=device)
            self.ref_y = torch.tensor(ref_npz['y'], dtype=torch.float32, device=device)
            X_ref, Y_ref = torch.meshgrid(self.ref_x, self.ref_y, indexing='ij')
            self.ref_X_flat = X_ref.reshape(-1)
            self.ref_Y_flat = Y_ref.reshape(-1)
            if 'scalar_flux' in ref_npz:
                self.ref_phi = torch.tensor(ref_npz['scalar_flux'], dtype=torch.float32, device=device)
            else:
                self.ref_phi = torch.tensor(ref_npz['phi'], dtype=torch.float32, device=device)
            self.ref_keff = float(ref_npz['keff']) if 'keff' in ref_npz else 0.0
            if self.rank == 0:
                print(f"[REF] Reference k_eff = {self.ref_keff:.6f}")
            self.ref_data = ref_npz
        else:
            if self.rank == 0:
                print(f"[REF] Warning: Reference file {args.ref_path} not found.")

        # ===== 网络与 k_eff 初始化 =====
        if self.is_hard:
            self.model = HardInterfaceNet2D(
                x_end=args.x_end, y_end=args.y_end,
                interfaces_x=args.interfaces_x, interfaces_y=args.interfaces_y,
                bc_left=args.bc_left, bc_right=args.bc_right,
                bc_bottom=args.bc_bottom, bc_top=args.bc_top,
                sigma_t=args.sigma_t, sigma_s=args.sigma_s, nu_sigma_f=args.nu_sigma_f,
                bc_mode='all_hard_buffer', delta=args.delta,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden,
                n_layers=args.n_layers, sigma=args.fourier_sigma, vacuum_mode=args.vac_mode
            ).to(device)
        else:
            self.model = SoftInterfaceNet2D(
                x_end=args.x_end, y_end=args.y_end,
                interfaces_x=args.interfaces_x, interfaces_y=args.interfaces_y,
                fourier_dim=args.fourier_dim, n_hidden=args.n_hidden,
                n_layers=args.n_layers, sigma=args.fourier_sigma
            ).to(device)

        self.k_eff = torch.tensor(args.keff_init, dtype=torch.float32, device=device)

        # ===== Optimizer & Scheduler =====
        self.base_lr = args.lr
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=1.0, end_factor=0.1, total_iters=self.args.inner_epochs
        )
        
        if args.compile and hasattr(torch, 'compile'):
            if self.rank == 0:
                print(" [torch.compile] enabling...")
            self.model = torch.compile(self.model, dynamic=True, fullgraph=False)

        self.grad_clip = args.grad_clip

        self.nx_grid = 200
        self.ny_grid = 200
        self.x_grid = torch.linspace(0, self.x_end, self.nx_grid, device=device)
        self.y_grid = torch.linspace(0, self.y_end, self.ny_grid, device=device)
        X_grid, Y_grid = torch.meshgrid(self.x_grid, self.y_grid, indexing='ij')
        self.phi_old = torch.tensor(np.ones((self.nx_grid, self.ny_grid)), dtype=torch.float32, device=device).detach()

        if self.rank == 0:
            print(f" [INIT] guess ready. Mean={self.phi_old.mean().item():.4f}, "
                  f"Max={self.phi_old.max().item():.4f}")
            print(f" [METHOD] iterative | k_eff init: {self.k_eff.item():.5f}")

        self.outer_history = []
        self.inner_history = []

        # ===== 断点续训：恢复完整训练状态 =====
        self.start_outer = 0
        if getattr(args, 'resume', ''):
            self._resume_from_ckpt(args.resume)

    def _resume_from_ckpt(self, ckpt_path):
        """从 checkpoint 恢复训练状态（所有 rank 各自加载同一文件，参数一致）。

        恢复：模型/优化器状态、k_eff、phi_old、外迭代起点、outer_history
        （从 save_dir 的 npz 回读）。2D 版无 scaler / model_old。
        注意：续训后采样 RNG 序列与不间断运行不同（统计等价）。
        """
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f'[RESUME] checkpoint not found: {ckpt_path}')
        ckpt = torch.load(ckpt_path, map_location=device)

        # torch.compile 保存的 state_dict 键带 '_orig_mod.' 前缀，按当前模型状态对齐
        state = ckpt['model_state_dict']
        model_is_compiled = hasattr(self.model, '_orig_mod')
        ckpt_compiled = any(k.startswith('_orig_mod.') for k in state.keys())
        if ckpt_compiled and not model_is_compiled:
            state = {k[len('_orig_mod.'):]: v for k, v in state.items()}
        elif model_is_compiled and not ckpt_compiled:
            state = {'_orig_mod.' + k: v for k, v in state.items()}
        self.model.load_state_dict(state)

        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        self.k_eff = torch.tensor(float(ckpt['k_eff']),
                                  dtype=torch.float32, device=device)
        self.phi_old = torch.tensor(np.asarray(ckpt['phi_old']),
                                    dtype=torch.float32, device=device).detach()
        self.start_outer = int(ckpt['outer_iter'])

        # outer_history 从 case 目录的 npz 回读（收敛判据与画图连续）
        # 目录名含 vac_mode 后缀，文件名不含（与原保存逻辑一致）
        case_dir = os.path.join(
            self.args.save_dir,
            f"2d_v8_{self.args.bc_mode}_seed{self.args.seed}"
            f"_method_iterative_{self.args.vac_mode}")
        case_name = f"2d_v8_{self.args.bc_mode}_seed{self.args.seed}_method_iterative"
        hist_path = os.path.join(case_dir, f"{case_name}_outer_history.npz")
        if os.path.exists(hist_path):
            h = np.load(hist_path)
            self.outer_history = [
                {k: (int(h[k][i]) if k == 'outer_iter' else float(h[k][i]))
                 for k in h.files}
                for i in range(len(h['outer_iter']))]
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

    def region_idx(self, x, y):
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
        return idx_x * self.n_regions_y + idx_y

    def _interp_phi_old(self, x, y):
        x = torch.clamp(x, 0.0, self.x_end)
        y = torch.clamp(y, 0.0, self.y_end)
        ix = torch.searchsorted(self.x_grid.contiguous(), x.contiguous()) - 1
        ix = torch.clamp(ix, 0, len(self.x_grid) - 2)
        iy = torch.searchsorted(self.y_grid.contiguous(), y.contiguous()) - 1
        iy = torch.clamp(iy, 0, len(self.y_grid) - 2)

        x0, x1 = self.x_grid[ix], self.x_grid[ix + 1]
        y0, y1 = self.y_grid[iy], self.y_grid[iy + 1]
        tx = (x - x0) / (x1 - x0 + 1e-12)
        ty = (y - y0) / (y1 - y0 + 1e-12)
        phi00 = self.phi_old[ix, iy]
        phi01 = self.phi_old[ix, iy + 1]
        phi10 = self.phi_old[ix + 1, iy]
        phi11 = self.phi_old[ix + 1, iy + 1]
        return ((1 - tx) * (1 - ty) * phi00 + (1 - tx) * ty * phi01 +
                tx * (1 - ty) * phi10 + tx * ty * phi11)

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
        types = []
        for i in range(x.shape[0]):
            if i < n_uni_local:
                types.append('interior')
            elif i < n_uni_local + x_bc.shape[0]:
                types.append('boundary')
            else:
                types.append('interface')
        return x, y, types

    # ============================================================
    # PDE Loss: 固定源（iterative）
    # 【修改】移除点排除逻辑，对所有采样点计算 PDE 残差
    # ============================================================
    def compute_pde_loss_fixed_source_chunked(self, x, y, chunk_size=500):
        # 删除了排除几何边界和材料界面附近点的逻辑
        # 现在直接对所有传入的采样点 x, y 进行计算
        
        N_pts = x.shape[0]
        n_ang = self.n_angles

        # 预处理：为了统计各区域的损失，需要预先计算 rid_all_full
        # 注意：这里不再过滤点，所以 N_pts 即为采样点总数
        with torch.no_grad():
            x_exp = x.repeat_interleave(n_ang)
            y_exp = y.repeat_interleave(n_ang)
            rid_all_full = self.region_idx(x_exp, y_exp)
            region_total_count = [0 for _ in range(self.n_regions)]
            for r in range(self.n_regions):
                region_total_count[r] = (rid_all_full == r).sum().item()

        phi_sum = 0.0
        n_phi = 0
        region_sq_sum_log = [0.0 for _ in range(self.n_regions)]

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
            phi_sum += phi_chunk.sum().item()
            n_phi += n_c

            grads = torch.autograd.grad(
                psi_all, [x_all, y_all],
                grad_outputs=torch.ones_like(psi_all),
                create_graph=True
            )
            dpsi_dx, dpsi_dy = grads[0], grads[1]

            stream = mu_x_all * dpsi_dx + mu_y_all * dpsi_dy
            rid_all = self.region_idx(x_all, y_all)
            phi_old_all = self._interp_phi_old(x_chunk, y_chunk).repeat_interleave(n_ang)

            # 【修改】2D 平面运动模型：源项归一化用 2*pi（而非 4*pi）
            scatter_source = self.sigma_s[rid_all] * phi_old_all / (2.0 * np.pi)
            fission_source = self.nu_sigma_f[rid_all] * phi_old_all / (2.0 * np.pi * self.k_eff)
            absorption = self.sigma_t[rid_all] * psi_all

            residual = stream + absorption - scatter_source - fission_source

            loss_pde_chunk = torch.tensor(0.0, device=device)
            for r in range(self.n_regions):
                mask_r = (rid_all == r)
                if mask_r.any():
                    sq_sum = (residual[mask_r] ** 2).sum()
                    region_sq_sum_log[r] += sq_sum.item()
                    # 如果总计数不为零，则累加
                    if region_total_count[r] > 0:
                        loss_pde_chunk = loss_pde_chunk + sq_sum / region_total_count[r]

            if loss_pde_chunk.requires_grad:
                loss_pde_chunk.backward()

        loss_pde_val = 0.0
        for r in range(self.n_regions):
            if region_total_count[r] > 0:
                loss_pde_val += region_sq_sum_log[r] / region_total_count[r]
        
        phi_mean_val = phi_sum / n_phi if n_phi > 0 else 0.0
        return loss_pde_val, phi_mean_val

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

    def evaluate_angular_flux(self, x, y):
        N_pts = x.shape[0]
        n_ang = self.n_eval_angles
        chunk = 2000
        psi_all = torch.empty(N_pts, n_ang, device=device, dtype=torch.float32)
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
                psi_all[i:i + chunk] = psi.reshape(n_c, n_ang)
        return psi_all

    def compute_leakage(self):
        with torch.no_grad():
            leak = 0.0
            n = 10000
            eval_chunk = 500
            def _boundary_leak(x_s, y_s, mu_x_out, mu_y_out, w_out, axis):
                n_pts = x_s.shape[0]
                n_ang = mu_x_out.shape[0]
                local_leak = 0.0
                for i in range(0, n_pts, eval_chunk):
                    x_c = x_s[i:i + eval_chunk]
                    y_c = y_s[i:i + eval_chunk]
                    n_c = x_c.shape[0]
                    x_rep = x_c.repeat_interleave(n_ang)
                    y_rep = y_c.repeat_interleave(n_ang)
                    mx_rep = mu_x_out.repeat(n_c)
                    my_rep = mu_y_out.repeat(n_c)
                    psi = self.model(x_rep, y_rep, mx_rep, my_rep)
                    psi_mat = psi.reshape(n_c, n_ang)
                    if axis == 'x':
                        local_leak += (torch.abs(mu_x_out) * w_out * psi_mat).sum().item()
                    else:
                        local_leak += (torch.abs(mu_y_out) * w_out * psi_mat).sum().item()
                return local_leak

            if self.args.bc_left == 'V':
                x0 = torch.zeros(n, device=device)
                y0 = torch.rand(n, device=device) * self.y_end
                mask = self.mu_eval_x < 0
                if mask.any():
                    leak += _boundary_leak(x0, y0, self.mu_eval_x[mask], self.mu_eval_y[mask], self.w_eval[mask], 'x') * (self.y_end / n)

            if self.args.bc_right == 'V':
                x1 = torch.full((n,), self.x_end, device=device)
                y1 = torch.rand(n, device=device) * self.y_end
                mask = self.mu_eval_x > 0
                if mask.any():
                    leak += _boundary_leak(x1, y1, self.mu_eval_x[mask], self.mu_eval_y[mask], self.w_eval[mask], 'x') * (self.y_end / n)

            if self.args.bc_bottom == 'V':
                x0 = torch.rand(n, device=device) * self.x_end
                y0 = torch.zeros(n, device=device)
                mask = self.mu_eval_y < 0
                if mask.any():
                    leak += _boundary_leak(x0, y0, self.mu_eval_x[mask], self.mu_eval_y[mask], self.w_eval[mask], 'y') * (self.x_end / n)

            if self.args.bc_top == 'V':
                x1 = torch.rand(n, device=device) * self.x_end
                y1 = torch.full((n,), self.y_end, device=device)
                mask = self.mu_eval_y > 0
                if mask.any():
                    leak += _boundary_leak(x1, y1, self.mu_eval_x[mask], self.mu_eval_y[mask], self.w_eval[mask], 'y') * (self.x_end / n)
            return leak




    def inner_training(self, outer_iter):
        # ========== 稳定 LR 策略 ==========
        # 衰减比 = rebound × end_factor = 5.0 × 0.1 = 0.5（每轮减半）
        REBOUND = 5.0
        END_FACTOR = 0.1
        MIN_START_LR = 1e-5  # 下限防止 LR 过小

        if outer_iter == 0:
            current_start_lr = self.base_lr
        else:
            # 继承上一轮末态 LR，回弹 5 倍（不超过 base_lr）
            last_lr = self.inner_history[-1]['lr'][-1] if self.inner_history else self.base_lr * END_FACTOR
            current_start_lr = min(self.base_lr, max(MIN_START_LR, last_lr * REBOUND))

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = current_start_lr

        # 检测 k_eff 跳跃，决定是否启用 warmup
        k_jump = 0.0
        if self.outer_history:
            k_jump = abs(self.outer_history[-1]['k_new'] - self.outer_history[-1]['k_eff'])
        warmup_epochs = 300 if k_jump > 0.05 else 0

        if warmup_epochs > 0 and warmup_epochs < self.args.inner_epochs:
            # Warmup: 从 10% 线性升温到 100% 当前 start_lr
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=0.1, end_factor=1.0,
                total_iters=warmup_epochs
            )
            # 主衰减: 从 100% 衰减到 10%
            main_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=1.0, end_factor=END_FACTOR,
                total_iters=self.args.inner_epochs - warmup_epochs
            )
        else:
            warmup_scheduler = None
            main_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=1.0, end_factor=END_FACTOR,
                total_iters=self.args.inner_epochs
            )

        if self.rank == 0:
            print(f"\n [LR] Outer {outer_iter+1}: start={current_start_lr:.3e}, "
                  f"warmup={warmup_epochs}, k_jump={k_jump:.4f}")

        print(f"\n --- Inner Iteration (Outer {outer_iter + 1}) ---")
        current_lr = self.optimizer.param_groups[0]['lr']
        print(f" [LR] Initial lr = {current_lr:.3e}")

        inner_hist = {
            'epoch': [], 'loss': [], 'loss_pde': [], 'loss_bc': [],
            'loss_if': [], 'loss_norm': [], 'phi_mean': [], 'lr': []
        }

        for epoch in range(self.args.inner_epochs):
            self.optimizer.zero_grad()
            x, y, types = self.sample_interior()

            if getattr(self.args, 'pde_chunk_size', 0) > 0:
                loss_pde_val, phi_mean_val = self.compute_pde_loss_fixed_source_chunked(
                    x, y, self.args.pde_chunk_size
                )
                loss_fick_val = 0.0
            else:
                loss_pde_val, phi_mean_val = 0.0, 0.0
                loss_fick_val = 0.0

            loss_bc = self.compute_bc_loss()
            loss_if = self.compute_interface_loss()

            if self.is_hard:
                w_bc, w_if = 0.0, 0.0
            else:
                w_bc, w_if = self.args.w_bc, self.args.w_if

            loss_aux = w_bc * loss_bc + w_if * loss_if
            if loss_aux.requires_grad:
                loss_aux.backward()

            if self.world_size > 1:
                for param in self.model.parameters():
                    if param.grad is not None:
                        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                        param.grad /= self.world_size

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            # 调度器步进
            if warmup_scheduler is not None and epoch < warmup_epochs:
                warmup_scheduler.step()
            else:
                main_scheduler.step()

            current_lr = self.optimizer.param_groups[0]['lr']

            loss_bc_val = loss_bc.item() if isinstance(loss_bc, torch.Tensor) else loss_bc
            loss_if_val = loss_if.item() if isinstance(loss_if, torch.Tensor) else loss_if

            loss_vals = torch.tensor([
                loss_pde_val, loss_fick_val, loss_bc_val, loss_if_val, phi_mean_val
            ], device=device)

            if self.world_size > 1:
                dist.all_reduce(loss_vals, op=dist.ReduceOp.SUM)
                loss_vals /= self.world_size

            loss_pde_val, loss_fick_val, loss_bc_val, loss_if_val, phi_mean_val = loss_vals.tolist()

            if epoch % self.args.inner_log_freq == 0 or epoch == self.args.inner_epochs - 1:
                total_display = loss_pde_val + w_bc * loss_bc_val + w_if * loss_if_val
                inner_hist['epoch'].append(epoch)
                inner_hist['loss'].append(total_display)
                inner_hist['loss_pde'].append(loss_pde_val)
                inner_hist['loss_bc'].append(loss_bc_val)
                inner_hist['loss_if'].append(loss_if_val)
                inner_hist['loss_norm'].append(loss_fick_val)
                inner_hist['phi_mean'].append(phi_mean_val)
                inner_hist['lr'].append(current_lr)

                if self.rank == 0:
                    print(f" inner ep:{epoch:4d} | lr:{current_lr:.3e} | "
                          f"loss:{total_display:.3e} | pde:{loss_pde_val:.3e} | "
                          f"bc:{loss_bc_val:.3e} | if:{loss_if_val:.3e} | "
                          f"norm:{loss_fick_val:.3e} | phi_mean:{phi_mean_val:.4f}")

        self.inner_history.append(inner_hist)
        return inner_hist






    def outer_iteration(self, save_dir):
        if self.rank == 0:
            print(f"\n{'='*70}")
            print(f" 2D 4-Region Source Iteration | Regions: {self.n_regions}")
            print(f" BC mode: {self.args.bc_mode}")
            if self.args.angle_method == 'standard_sn':
                print(f" Angle: Standard SN S{4*self.args.sn_order} ({self.n_angles} angles, 2D plane)")
            else:
                print(f" Angle: Uniform ({self.n_angles} angles, 2D plane)")
            print(f" sigma_t={self.args.sigma_t} | sigma_s={self.args.sigma_s} | nu_sigma_f={self.args.nu_sigma_f}")
            print(f" k_eff init: {self.k_eff.item():.5f}")
            print(f" Outer iters: {self.args.n_outer_iters} | Inner epochs: {self.args.inner_epochs}")
            print(f"{'='*70}\n")

        nx, ny = self.nx_grid, self.ny_grid
        x_eval = torch.linspace(0, self.x_end, nx, device=device)
        y_eval = torch.linspace(0, self.y_end, ny, device=device)
        X, Y = torch.meshgrid(x_eval, y_eval, indexing='ij')
        x_flat = X.reshape(-1)
        y_flat = Y.reshape(-1)
        dx = self.x_end / (nx - 1)
        dy = self.y_end / (ny - 1)
        dV = dx * dy

        # ✅ 【新增】构造二维梯形积分的权重矩阵
        # 在边界处权重为 0.5，在内部权重为 1.0
        wx = torch.ones(nx, device=device)
        wx[0] = 0.5
        wx[-1] = 0.5
        wy = torch.ones(ny, device=device)
        wy[0] = 0.5
        wy[-1] = 0.5
        # 生成二维权重网格, shape 为 [nx, ny]
        W_trapz = torch.outer(wx, wy)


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
                phi_new = self.evaluate_scalar_flux(x_flat, y_flat).reshape(nx, ny)
                phi_new_nonneg = torch.clamp(phi_new, min=0.0)
                phi_mean = phi_new_nonneg.mean()
                if phi_mean > 1e-12:
                    phi_norm = phi_new_nonneg / phi_mean
                else:
                    phi_norm = phi_new_nonneg
                
                rid = self.region_idx(x_flat, y_flat).reshape(nx, ny)
                
                #production = torch.sum(self.nu_sigma_f[rid] * phi_new_nonneg) * dV
                #absorption = torch.sum(self.sigma_a[rid] * phi_new_nonneg) * dV

                production = torch.sum(self.nu_sigma_f[rid] * phi_new_nonneg * W_trapz) * dV
                absorption = torch.sum(self.sigma_a[rid] * phi_new_nonneg * W_trapz) * dV


                leak = self.compute_leakage()
                total_loss_val = absorption.item() + leak

                k_new = self.k_eff.item()
                if total_loss_val > 1e-12:
                    k_new = production.item() / total_loss_val

                # Iterative k_eff update
                self.k_eff = torch.tensor(
                    (1 - self.args.keff_damping) * self.k_eff.item() + self.args.keff_damping * k_new,
                    dtype=torch.float32, device=device
                )
                if self.world_size > 1:
                    dist.broadcast(self.k_eff, src=0)
                
                delta_phi_val = torch.mean((phi_norm - self.phi_old) ** 2).item()
                self.phi_old = phi_norm.detach()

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
                case_name = f"2d_v8_{self.args.bc_mode}_seed{self.args.seed}_method_iterative"
                self.save_history(save_dir, case_name)
                if self.rank == 0:
                    ckpt_path = os.path.join(save_dir, f"{case_name}_outer_{outer_iter+1}.pt")
                    self.save_checkpoint(ckpt_path, outer_iter + 1)

                if outer_iter > 0 and self.rank == 0:
                    prev = self.outer_history[-2]
                    curr = self.outer_history[-1]
                    dk = abs(curr['k_eff'] - prev['k_eff'])
                    dphi = curr['delta_phi']
                    if dk < self.args.keff_tol and dphi < self.args.phi_tol:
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
            phi_pinn = self.evaluate_scalar_flux(self.ref_X_flat, self.ref_Y_flat).reshape(
                len(self.ref_x), len(self.ref_y))
            phi_pinn_mean = phi_pinn.mean()
            phi_pinn_norm = phi_pinn / phi_pinn_mean if phi_pinn_mean > 1e-12 else phi_pinn
            phi_openmc = self.ref_phi
            phi_openmc_mean = phi_openmc.mean()
            phi_openmc_norm = phi_openmc / phi_openmc_mean if phi_openmc_mean > 1e-12 else phi_openmc
            rel_err = torch.abs(phi_pinn_norm - phi_openmc_norm) / (phi_openmc_norm + 1e-12)
            
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            im0 = axes[0].imshow(phi_pinn_norm.cpu().numpy().T, extent=[0, self.x_end, 0, self.y_end], origin='lower', cmap='viridis')
            axes[0].set_title(f'PINN Flux (k_eff={self.k_eff.item():.5f})')
            axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
            fig.colorbar(im0, ax=axes[0])
            
            im1 = axes[1].imshow(phi_openmc_norm.cpu().numpy().T, extent=[0, self.x_end, 0, self.y_end], origin='lower', cmap='viridis')
            axes[1].set_title(f'Reference Flux (k_eff={self.ref_keff:.5f})')
            axes[1].set_xlabel('x'); axes[1].set_ylabel('y')
            fig.colorbar(im1, ax=axes[1])
            
            im2 = axes[2].imshow(rel_err.cpu().numpy().T, extent=[0, self.x_end, 0, self.y_end], origin='lower', cmap='hot_r', vmax=0.5)
            axes[2].set_title(f'Relative Error (Max={rel_err.max().item():.4f})')
            axes[2].set_xlabel('x'); axes[2].set_ylabel('y')
            fig.colorbar(im2, ax=axes[2])
            plt.tight_layout()
            plot_path = (f"{save_dir}/hard_comparison_outer_{outer_iter+1}.png" if self.is_hard 
                         else f"{save_dir}/soft_comparison_outer_{outer_iter+1}.png")
            plt.savefig(plot_path, dpi=150)
            plt.close(fig)
            print(f" [PLOT] Saved comparison plot to {plot_path}")

    def save_reference(self, filepath):
        if self.rank != 0: return
        with torch.no_grad():
            nx, ny = 100, 100
            x_eval = torch.linspace(0, self.x_end, nx, device=device)
            y_eval = torch.linspace(0, self.y_end, ny, device=device)
            X, Y = torch.meshgrid(x_eval, y_eval, indexing='ij')
            x_flat = X.reshape(-1)
            y_flat = Y.reshape(-1)
            psi_eval = self.evaluate_angular_flux(x_flat, y_flat)
            psi_eval = psi_eval.reshape(nx, ny, self.n_eval_angles)
            phi_eval = torch.sum(psi_eval * self.w_eval.unsqueeze(0).unsqueeze(0), dim=2)
            phi_eval = phi_eval / phi_eval.mean()
            np.savez(filepath, 
                     x=x_eval.cpu().numpy(), y=y_eval.cpu().numpy(), 
                     scalar_flux=phi_eval.cpu().numpy(), angular_flux=psi_eval.cpu().numpy(),
                     mu_x=self.mu_eval_x.cpu().numpy(), mu_y=self.mu_eval_y.cpu().numpy(), w=self.w_eval.cpu().numpy(),
                     keff=self.k_eff.item(), 
                     interfaces_x=np.array(self.args.interfaces_x), interfaces_y=np.array(self.args.interfaces_y),
                     sigma_t=np.array(self.args.sigma_t), sigma_s=np.array(self.args.sigma_s), nu_sigma_f=np.array(self.args.nu_sigma_f))
            print(f"\n Reference saved: {filepath}")

    def save_checkpoint(self, filepath, outer_iter):
        if self.rank != 0: return
        ckpt = {
            'outer_iter': outer_iter,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'k_eff': self.k_eff.item(),
            'phi_old': self.phi_old.cpu().numpy(),
            'args': vars(self.args),
        }
        torch.save(ckpt, filepath)
        print(f" Checkpoint saved: {filepath}")

    def save_history(self, save_dir, case_name):
        if self.rank != 0: return
        os.makedirs(save_dir, exist_ok=True)
        if self.args.method == 'iterative':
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
        if not self.is_hard or self.rank != 0: return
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

    n_reg = (len(args.interfaces_x) + 1) * (len(args.interfaces_y) + 1)
    assert len(args.sigma_t) == n_reg
    assert len(args.sigma_s) == n_reg
    assert len(args.nu_sigma_f) == n_reg

    case_dir = os.path.join(args.save_dir, f"2d_v8_{args.bc_mode}_seed{args.seed}_method_iterative_{args.vac_mode}")
    os.makedirs(case_dir, exist_ok=True)
    if rank == 0:
        print(f"\n[SETUP] Case directory: {case_dir}")

    trainer = SourceIterationTrainer2D(args, rank=rank, local_rank=local_rank, world_size=world_size)
    trainer.verify_hard_constraints(n_check=5000)
    
    # 仅运行 iterative 方法
    trainer.outer_iteration(case_dir)
    
    ref_path = os.path.join(case_dir, args.output)
    trainer.save_reference(ref_path)
    case_name = f"2d_v8_{args.bc_mode}_seed{args.seed}_method_iterative_{args.vac_mode}"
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
        print("\n" + "=" * 70)
        print(f" 2D 4-Region PINN Completed | Method: iterative")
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




    parser = argparse.ArgumentParser(description='2D 4-Region PINN: 2D plane SN discretization')
    # Geometry
    parser.add_argument('--x_end', type=float, default=1.0)
    parser.add_argument('--y_end', type=float, default=1.0)
    parser.add_argument('--interfaces_x', type=float, nargs='+', default=[0.5])
    parser.add_argument('--interfaces_y', type=float, nargs='+', default=[0.5])
    # Materials
    parser.add_argument('--sigma_t', type=float, nargs='+', default=[1.0, 0.8, 0.9, 0.7])
    parser.add_argument('--sigma_s', type=float, nargs='+', default=[0.7, 0.75, 0.65, 0.7])
    parser.add_argument('--nu_sigma_f', type=float, nargs='+', default=[0.8, 0.0, 0.7, 0.0])
    # Boundary conditions
    parser.add_argument('--bc_left', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_right', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_bottom', type=str, default='R', choices=['V', 'R'])
    parser.add_argument('--bc_top', type=str, default='V', choices=['V', 'R'])
    parser.add_argument('--bc_mode', type=str, default='all_hard_buffer', choices=['all_hard_buffer', 'all_soft'])

    parser.add_argument('--vac_mode', type=str, default='char', choices=['ie', 'char'])

    # k_eff
    parser.add_argument('--keff_init', type=float, default=1.0)
    parser.add_argument('--keff_damping', type=float, default=0.3)
    parser.add_argument('--keff_tol', type=float, default=1e-10)
    parser.add_argument('--phi_tol', type=float, default=1e-10)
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
    parser.add_argument('--pde_chunk_size', type=int, default=8000, help='PDE sampling points chunk size. 0=disable chunking')

    # Angles
    parser.add_argument('--angle_method', type=str, default='standard_sn', choices=['standard_sn', 'uniform'])
    parser.add_argument('--sn_order', type=int, default=8, help='Angles per quadrant (standard_sn: total=4*sn_order; uniform: total=sn_order)')
    # Loss weights
    parser.add_argument('--w_bc', type=float, default=200.0)
    parser.add_argument('--w_if', type=float, default=200.0)
    # Training
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--resume', type=str, default='',
                        help='断点续训：指定 checkpoint 路径（如 ..._outer_15.pt）。'
                             '需保持 seed/sn_order/vac_mode 等参数与原运行一致，'
                             '并将 --n_outer_iters 设为目标总外迭代数。')
    # 删除了 adjoint 选项，仅保留 iterative
    parser.add_argument('--method', type=str, default='iterative', choices=['iterative'])
    parser.add_argument('--n_outer_iters', type=int, default=20)
    parser.add_argument('--inner_epochs', type=int, default=5000)
    parser.add_argument('--inner_log_freq', type=int, default=500)
    # I/O
    parser.add_argument('--ref_path', type=str, default='sn_2d_reference.npz')
    parser.add_argument('--plot_freq', type=int, default=1)
    parser.add_argument('--output', type=str, default='output.npz')
    parser.add_argument('--save_dir', type=str, default='case2d_results')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=30)
    parser.add_argument('--gpus', type=str, default=None, 
                        help='Comma-separated GPU IDs to use, e.g. "0,1,2". If not specified, use all available GPUs.')
        
    args = parser.parse_args()
    print(f"gpu:{args.gpus}")


    if 'RANK' not in os.environ:
        nprocs = torch.cuda.device_count() if torch.cuda.is_available() else 1
        mp.spawn(run_worker, args=(args,), nprocs=nprocs, join=True)
    else:
        _run_training(args)




if __name__ == '__main__':
    main()