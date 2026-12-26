#!/usr/bin/env python3
"""
train_unified_1d_v2.py — 固定源一维中子输运 PINN (增强诊断版)

相比v10.2的增强:
1. 训练历史新增: loss_bc_vac, loss_bc_ref（拆分）, 边界Violation, 边界中子流 J_left/J_right,
   标量通量RMSE/rel_RMSE（若提供OpenMC基准）。
2. 最终快照新增: 边界角通量分布、逐点PDE残差空间分布。
3. 支持从命令行传入OpenMC基准文件路径 (--reference)。
4. 支持通过 --seed 设置随机种子，保证结果可复现。
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from net1d_v2 import PsiNet1D

device = None


def generate_gauss_quadrature(order, device):
    mu, w = leggauss(order)
    return torch.tensor(mu, dtype=torch.float32, device=device), \
           torch.tensor(w, dtype=torch.float32, device=device)


class UnifiedTrainer1D:
    def __init__(self, mode, bc_x0, bc_x1, sigma_t, sigma_s, Q_x0, Q_x1,
                 delta=0.05, fourier_dim=64,
                 n_mu_rand=16, quad_order_phi=16, quad_order_eval=128,
                 n_interior=4000, n_bc_per_face=1000,n_hidden =256,
                 lr=1e-3, grad_clip=5.0, save_every=5000,
                 boundary_sample_ratio=0.1, vacuum_mode='mask',
                 eval_every=200,epochs=40000):

        self.mode = mode

        self.is_hard = (mode == 'all_hard')
        self.is_all_soft = (mode == 'all_soft')
        self.vacuum_mode = vacuum_mode
        self.apply_vacuum_hard = (mode == 'all_hard')

        use_reflective_hard = (mode in ['all_hard', 'vac_soft'])
        self.model = PsiNet1D(
            bc_x0, bc_x1, delta=delta, fourier_dim=fourier_dim,
            vacuum_mode=vacuum_mode, use_reflective_hard=use_reflective_hard,n_hidden=n_hidden
        ).to(device)

        self.bc_cfg = {"x0": bc_x0, "x1": bc_x1}
        self.bc_x0 = bc_x0
        self.bc_x1 = bc_x1

        self.sigma_t = sigma_t
        self.sigma_s = sigma_s
        self.Q_x0 = Q_x0
        self.Q_x1 = Q_x1
        self.delta = delta
        self.grad_clip = grad_clip
        self.save_every = save_every
        self.boundary_sample_ratio = boundary_sample_ratio



        
        self.eval_every = eval_every
        self.n_vacuum_faces = 0
        if self.bc_x0 == "V":
            self.n_vacuum_faces += 1
        if self.bc_x1 == "V":
            self.n_vacuum_faces += 1

        # 角度参数
        self.n_mu_rand = n_mu_rand
        self.mu_phi, self.w_phi = generate_gauss_quadrature(quad_order_phi, device)
        self.n_phi = len(self.mu_phi)

        self.mu_eval, self.w_eval = generate_gauss_quadrature(quad_order_eval, device)
        self.n_eval = len(self.mu_eval)

        self.n_interior = n_interior
        self.n_bc_per_face = n_bc_per_face

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=1e-6
        )
        self.x_eval = torch.linspace(0, 1, 200, device=device)

    # ── 采样 ──
    def _sample_interior(self):

        #if self.is_hard:
        #    x_min = self.delta 
        #    x_max = 1.0 - self.delta 
        #    return torch.rand(self.n_interior, device=device) * (x_max - x_min) + x_min

        n_total = self.n_interior
        n_boundary = int(n_total * self.boundary_sample_ratio)
        n_uniform = n_total - n_boundary
        x_uniform = torch.rand(n_uniform, device=device)



        n_per_face = n_boundary // 2
        x_boundary_list = []

        strip = min(3.0 * self.delta, 0.5)

        x_boundary_list.append(torch.rand(n_per_face, device=device) * strip)
        x_boundary_list.append(1.0 - torch.rand(n_per_face, device=device) * strip)

        x_boundary = torch.cat(x_boundary_list)
        x = torch.cat([x_uniform, x_boundary])
        perm = torch.randperm(x.shape[0], device=device)
        return x[perm]

    # ── PDE 损失 ──
    # ── PDE 损失 (空间维度 mini-batching，防止OOM) ──
    def _compute_pde_loss(self, x):
        N_pts = x.shape[0]
        n_sn = self.n_phi
        n_rand = self.n_mu_rand
        n_total = n_sn + n_rand

        # 根据单batch最大展开样本数，计算空间batch大小
        # 每个空间点展开为 n_total 个 (x, mu) 样本
        spatial_bs = N_pts

        loss_pde_sum = 0.0  # 累加平方和，最后统一除

        for i in range(0, N_pts, spatial_bs):
            x_batch = x[i:i + spatial_bs]
            n_batch = x_batch.shape[0]

            # 1) 角度拼接
            mu_sn = self.mu_phi.repeat(n_batch)
            if n_rand > 0:
                mu_rand = (torch.rand(n_batch, n_rand, device=device) * 2 - 1).reshape(-1)
                mu_all = torch.cat([mu_sn, mu_rand])
            else:
                mu_all = mu_sn

            # 2) 单次前向传播（仅当前空间batch）
            x_all = x_batch.repeat_interleave(n_total).requires_grad_(True)
            psi_all = self.model(x_all, mu_all, apply_vacuum=self.apply_vacuum_hard)

            # 3) 拆分SN部分，积分得标通量 phi_batch
            psi_sn = psi_all[:n_batch * n_sn].reshape(n_batch, n_sn)
            phi_batch = torch.sum(psi_sn * self.w_phi.unsqueeze(0), dim=1)

            # 4) 求空间导数
            grads = torch.autograd.grad(
                psi_all, x_all,
                grad_outputs=torch.ones_like(psi_all),
                create_graph=True
            )[0]

            # 5) PDE 残差（当前batch的全部角度）
            stream = mu_all * grads
            absorption = self.sigma_t * psi_all

            Q_spatial = self.Q_x0 * (1.0 - x_batch) + self.Q_x1 * x_batch
            source = (Q_spatial / 2.0).repeat_interleave(n_total) + \
                     (self.sigma_s / 2.0) * phi_batch.repeat_interleave(n_total)

            residual = stream + absorption - source
            loss_pde_sum += (residual ** 2).sum()

        # 全局平均，保证与不分批时 .mean() 严格等价
        loss_pde = loss_pde_sum / (N_pts * n_total)

        # phi 在训练循环中未被使用，返回 dummy 以兼容接口
        return loss_pde, torch.tensor(0.0, device=device)

    # ── 真空 BC 损失 ──
    def _compute_vacuum_bc_loss(self):
        if self.apply_vacuum_hard:
            return torch.tensor(0.0, device=device)

        bc_loss = torch.tensor(0.0, device=device)
        n_bc = self.n_bc_per_face

        for face, val in self.bc_cfg.items():
            if val != 'V':
                continue

            x_s = (torch.zeros(n_bc, device=device) if face == 'x0' else torch.ones(n_bc, device=device))

            if self.n_mu_rand > 0:
                if face == 'x0':
                    mu_angles = torch.rand(n_bc, self.n_mu_rand, device=device)
                else:
                    mu_angles = torch.rand(n_bc, self.n_mu_rand, device=device) * (-1.0)
                n_ang = self.n_mu_rand
            else:
                if face == 'x0':
                    mask = self.mu_phi > 0
                else:
                    mask = self.mu_phi < 0
                mu_in = self.mu_phi[mask]
                if len(mu_in) == 0:
                    continue
                mu_angles = mu_in.unsqueeze(0).repeat(n_bc, 1)
                n_ang = len(mu_in)

            mu_flat = mu_angles.reshape(-1)
            x_rep = x_s.repeat_interleave(n_ang)

            psi_rep = self.model(x_rep, mu_flat, apply_vacuum=False)
            psi_mat = psi_rep.reshape(n_bc, n_ang)
            bc_loss = bc_loss + (psi_mat ** 2).mean()

        return bc_loss

    # ── 反射 BC 损失 ──
    def _compute_reflective_bc_loss(self):
        bc_loss = torch.tensor(0.0, device=device)
        n_bc = self.n_bc_per_face

        for face, val in self.bc_cfg.items():
            if val != 'R':
                continue

            x_s = (torch.zeros(n_bc, device=device) if face == 'x0' else torch.ones(n_bc, device=device))

            if self.n_mu_rand > 0:
                mu_angles = torch.rand(n_bc, self.n_mu_rand, device=device)
                n_ang = self.n_mu_rand
            else:
                mask = self.mu_phi > 0
                mu_pos = self.mu_phi[mask]
                if len(mu_pos) == 0:
                    continue
                mu_angles = mu_pos.unsqueeze(0).repeat(n_bc, 1)
                n_ang = len(mu_pos)

            mu_flat = mu_angles.reshape(-1)
            x_rep = x_s.repeat_interleave(n_ang)

            psi_rep = self.model(x_rep, mu_flat, apply_vacuum=self.apply_vacuum_hard)
            psi_mirror = self.model(x_rep, -mu_flat, apply_vacuum=self.apply_vacuum_hard)

            psi_mat = psi_rep.reshape(n_bc, n_ang)
            psi_mirror_mat = psi_mirror.reshape(n_bc, n_ang)
            bc_loss = bc_loss + (psi_mat - psi_mirror_mat).pow(2).mean()

        return bc_loss

    # ── 边界 Violation 诊断（硬约束的“机器精度”证据） ──
    def _compute_boundary_violation(self):
        with torch.no_grad():
            n_sample = 400
            vac_max, vac_mean, n_vac = 0.0, 0.0, 0
            for face, val in self.bc_cfg.items():
                if val != 'V':
                    continue
                x_b = 0.0 if face == 'x0' else 1.0
                x_s = torch.full((n_sample,), x_b, device=device)
                if face == 'x0':
                    mu_angles = torch.linspace(0.01, 1.0, n_sample, device=device)
                else:
                    mu_angles = torch.linspace(-1.0, -0.01, n_sample, device=device)
                psi = self.model(x_s, mu_angles, apply_vacuum=self.apply_vacuum_hard)
                viol = torch.abs(psi)
                vac_max = max(vac_max, viol.max().item())
                vac_mean += viol.mean().item()
                n_vac += 1
            vac_mean = vac_mean / max(n_vac, 1)

            ref_max, ref_mean, n_ref = 0.0, 0.0, 0
            for face, val in self.bc_cfg.items():
                if val != 'R':
                    continue
                x_b = 0.0 if face == 'x0' else 1.0
                x_s = torch.full((n_sample,), x_b, device=device)
                mu_pos = torch.linspace(0.01, 1.0, n_sample, device=device)
                psi_pos = self.model(x_s, mu_pos, apply_vacuum=self.apply_vacuum_hard)
                psi_neg = self.model(x_s, -mu_pos, apply_vacuum=self.apply_vacuum_hard)
                diff = torch.abs(psi_pos - psi_neg)
                ref_max = max(ref_max, diff.max().item())
                ref_mean += diff.mean().item()
                n_ref += 1
            ref_mean = ref_mean / max(n_ref, 1)

            return vac_max, vac_mean, ref_max, ref_mean

    # ── 边界中子流（带符号） ──
    def _compute_boundary_currents(self):
        with torch.no_grad():
            n_bc = 500
            J_left, J_right = None, None
            for face, val in self.bc_cfg.items():
                if val == 'V':
                    x_b = 0.0 if face == 'x0' else 1.0
                    x_s = torch.full((n_bc,), x_b, device=device)
                    mu_rep = self.mu_eval.repeat(n_bc)
                    x_rep = x_s.repeat_interleave(self.n_eval)
                    psi = self.model(x_rep, mu_rep, apply_vacuum=self.apply_vacuum_hard).reshape(n_bc, self.n_eval)

                    if face == 'x0':
                        mask_out = self.mu_eval < 0
                        J = (self.mu_eval[mask_out] * psi[:, mask_out] * self.w_eval[mask_out]).sum(dim=1).mean()
                        J_left = J.item()
                    else:
                        mask_out = self.mu_eval > 0
                        J = (self.mu_eval[mask_out] * psi[:, mask_out] * self.w_eval[mask_out]).sum(dim=1).mean()
                        J_right = J.item()
            return J_left, J_right

    # ── 标量通量评估 ──
    def _evaluate_scalar_flux(self, x):
        N_pts = x.shape[0]
        with torch.no_grad():
            psi_rep = self.model(
                x.repeat_interleave(self.n_eval),
                self.mu_eval.repeat(N_pts),
                apply_vacuum=self.apply_vacuum_hard
            )
            psi_mat = psi_rep.reshape(N_pts, self.n_eval)
            return torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)

    # ── 与OpenMC基准的RMSE ──
    def _compute_flux_rmse(self, ref_data):
        if ref_data is None:
            return None, None
        with torch.no_grad():
            x_ref = torch.tensor(ref_data['x'], dtype=torch.float32, device=device)
            phi_ref = torch.tensor(ref_data['scalar_flux'], dtype=torch.float32, device=device)
            phi_pinn = self._evaluate_scalar_flux(x_ref)
            rmse = torch.sqrt(((phi_pinn - phi_ref) ** 2).mean()).item()
            rel_rmse = (torch.abs(phi_pinn - phi_ref) / (torch.abs(phi_ref) + 1e-12)).mean().item()
            return rmse, rel_rmse

    # ── 边界角通量快照 ──
    def _get_boundary_angular_flux(self):
        with torch.no_grad():
            psi_vac = {}
            for face, val in self.bc_cfg.items():
                if val != 'V':
                    continue
                x_b = 0.0 if face == 'x0' else 1.0
                x_s = torch.full((self.n_eval,), x_b, device=device)
                mu = self.mu_eval
                psi = self.model(x_s, mu, apply_vacuum=self.apply_vacuum_hard)
                psi_vac[face] = (mu.cpu().numpy(), psi.cpu().numpy())

            psi_ref = {}
            for face, val in self.bc_cfg.items():
                if val != 'R':
                    continue
                x_b = 0.0 if face == 'x0' else 1.0
                x_s = torch.full((self.n_eval,), x_b, device=device)
                mu = self.mu_eval
                psi = self.model(x_s, mu, apply_vacuum=self.apply_vacuum_hard)
                psi_ref[face] = (mu.cpu().numpy(), psi.cpu().numpy())
            return psi_vac, psi_ref

    # ── 逐点PDE残差空间分布 ──
    def _get_pde_residual_profile(self, x_grid=None):
        if x_grid is None:
            x_grid = torch.linspace(0, 1, 200, device=device)
        x_grid = x_grid.requires_grad_(True)
        N_pts = x_grid.shape[0]
        mu = self.mu_eval.repeat(N_pts)
        x_rep = x_grid.repeat_interleave(self.n_eval)
        psi = self.model(x_rep, mu, apply_vacuum=self.apply_vacuum_hard)
        psi_mat = psi.reshape(N_pts, self.n_eval)
        phi = torch.sum(psi_mat * self.w_eval.unsqueeze(0), dim=1)

        grads = torch.autograd.grad(psi, x_rep, grad_outputs=torch.ones_like(psi), create_graph=True)[0]
        stream = mu * grads
        absorption = self.sigma_t * psi
        Q_spatial = self.Q_x0 * (1.0 - x_rep) + self.Q_x1 * x_rep
        source = (Q_spatial / 2.0) + (self.sigma_s / 2.0) * phi.repeat_interleave(self.n_eval)
        residual = stream + absorption - source
        res_mat = residual.reshape(N_pts, self.n_eval)
        res_mean = torch.mean(torch.abs(res_mat), dim=1)
        return x_grid.detach().cpu().numpy(), res_mean.detach().cpu().numpy()

    def _eval_flux_line(self):
        with torch.no_grad():
            phi = self._evaluate_scalar_flux(self.x_eval).cpu().numpy()
            return self.x_eval.cpu().numpy(), phi

    def save_checkpoint(self, filepath, epoch, history):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': history,
        }
        torch.save(checkpoint, filepath)
        print(f" 💾 Checkpoint saved: {filepath}")

    # ── 主训练循环 ──
    def run_and_collect(self, epochs, save_dir, case_name, ref_data=None):
        history = {
            'epoch': [], 'leakage': [], 'loss': [], 'loss_pde': [], 'loss_bc': [],
            'loss_bc_vac': [], 'loss_bc_ref': [],
            'vac_violation_max': [], 'vac_violation_mean': [],
            'ref_violation_max': [], 'ref_violation_mean': [],
            'J_left': [], 'J_right': [],
            'flux_rmse': [], 'flux_rel_rmse': []
        }

        for epoch in range(epochs + 1):
            self.optimizer.zero_grad()

            x = self._sample_interior()
            loss_pde, phi = self._compute_pde_loss(x)

            loss_bc_vac = self._compute_vacuum_bc_loss()
            loss_bc_ref = self._compute_reflective_bc_loss() if self.is_all_soft else torch.tensor(0.0, device=device)
            loss_bc = loss_bc_vac + loss_bc_ref

            loss = loss_pde + loss_bc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            self.scheduler.step()

            # 日志与诊断
            do_eval = (epoch % self.eval_every == 0) or (epoch == epochs)
            do_log = (epoch % 50 == 0)

            if do_eval or do_log:
                vac_max, vac_mean, ref_max, ref_mean = self._compute_boundary_violation()
                J_left, J_right = self._compute_boundary_currents()
                rmse, rel_rmse = self._compute_flux_rmse(ref_data)

                if do_eval:
                    history['epoch'].append(epoch)
                    history['leakage'].append(self._compute_leakage())
                    history['loss'].append(loss.item())
                    history['loss_pde'].append(loss_pde.item())
                    history['loss_bc'].append(loss_bc.item())
                    history['loss_bc_vac'].append(loss_bc_vac.item())
                    history['loss_bc_ref'].append(loss_bc_ref.item())
                    history['vac_violation_max'].append(vac_max)
                    history['vac_violation_mean'].append(vac_mean)
                    history['ref_violation_max'].append(ref_max)
                    history['ref_violation_mean'].append(ref_mean)
                    history['J_left'].append(J_left if J_left is not None else 0.0)
                    history['J_right'].append(J_right if J_right is not None else 0.0)
                    history['flux_rmse'].append(rmse if rmse is not None else 0.0)
                    history['flux_rel_rmse'].append(rel_rmse if rel_rmse is not None else 0.0)

                if do_log:
                    lr_now = self.optimizer.param_groups[0]['lr']
                    parts = [f"ep:{epoch:5d}", f"loss:{loss.item():.3e}",
                             f"pde:{loss_pde.item():.3e}", f"bc:{loss_bc.item():.3e}",
                             f"vac_v:{vac_max:.3e}", f"ref_v:{ref_max:.3e}",
                             f"lr:{lr_now:.1e}"]
                    print(" " + " ".join(parts))

            if self.save_every > 0 and epoch > 0 and epoch % self.save_every == 0:
                ckpt_path = os.path.join(save_dir, f"{case_name}_ckpt_ep{epoch}.pt")
                self.save_checkpoint(ckpt_path, epoch, history)

        # ── 最终快照 ──
        x_coord, phi_norm = self._eval_flux_line()
        psi_vac, psi_ref = self._get_boundary_angular_flux()
        res_x, res_val = self._get_pde_residual_profile()

        snapshots = {
            'flux_x': phi_norm,
            'flux_x_coord': x_coord,
            'psi_vac': psi_vac,      # dict: face -> (mu, psi)
            'psi_ref': psi_ref,      # dict: face -> (mu, psi)
            'pde_res_x': res_x,
            'pde_res_val': res_val,
        }

        final_ckpt = os.path.join(save_dir, f"{case_name}_final_ckpt.pt")
        self.save_checkpoint(final_ckpt, epochs, history)

        return history, snapshots

    def _compute_leakage(self):
        with torch.no_grad():
            J_leak = torch.tensor(0.0, device=device)
            n_bc = 500
            for face, val in self.bc_cfg.items():
                if val != 'V':
                    continue
                x_s = (torch.zeros(n_bc, device=device) if face == 'x0' else torch.ones(n_bc, device=device))
                psi_rep = self.model(
                    x_s.repeat_interleave(self.n_eval),
                    self.mu_eval.repeat(n_bc),
                    apply_vacuum=self.apply_vacuum_hard
                )
                psi_mat = psi_rep.reshape(n_bc, self.n_eval)
                if face == 'x0':
                    mask_out = (self.mu_eval < 0)
                    omega_n = torch.abs(self.mu_eval)
                else:
                    mask_out = (self.mu_eval > 0)
                    omega_n = self.mu_eval
                J_leak = J_leak + (torch.abs(omega_n) * psi_mat * self.w_eval * mask_out).sum() / n_bc
            return J_leak.item()


def main():
    parser = argparse.ArgumentParser(
        description='1D Fixed-Source PINN v2 (Enhanced Diagnostics)'
    )
    parser.add_argument('--mode', type=str, required=True,
                        choices=['all_hard', 'vac_soft', 'all_soft'])
    parser.add_argument('--vacuum_mode', type=str, default='mask',
                        choices=['mask', 'buffer'])

    parser.add_argument('--sigma_t', type=float, default=1.0)
    parser.add_argument('--sigma_s', type=float, default=0.7)
    parser.add_argument('--Q_x0', type=float, default=1.0)
    parser.add_argument('--Q_x1', type=float, default=1.0)
    parser.add_argument('--bc_x0', type=str, default="R", choices=['V', 'R'])
    parser.add_argument('--bc_x1', type=str, default="V", choices=['V', 'R'])

    parser.add_argument('--epochs', type=int, default=40000)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--delta', type=float, default=0.02)
    parser.add_argument('--n_interior', type=int, default=4000)
    parser.add_argument('--n_bc_per_face', type=int, default=1000)
    parser.add_argument('--n_hidden', type=int, default=256)

    parser.add_argument('--n_mu_rand', type=int, default=0)
    parser.add_argument('--quad_order_phi', type=int, default=16)
    parser.add_argument('--quad_order_eval', type=int, default=16)

    parser.add_argument('--boundary_sample_ratio', type=float, default=0.1)
    parser.add_argument('--save_every', type=int, default=5000)
    parser.add_argument('--eval_every', type=int, default=200,
                        help='Frequency (epochs) for detailed diagnostics (violation, currents, rmse)')
    parser.add_argument('--reference', type=str, default="openmc_case1A_RV_11.npz",
                        help='Path to OpenMC reference .npz file (must contain x and phi)')
    parser.add_argument('--gpu', type=int, default=0, choices=[0, 1,2,3])
    # ===== 新增：随机种子参数 =====
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility (PyTorch + NumPy)')
    args = parser.parse_args()

    global device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ===== 新增：设置随机种子 =====
    if args.seed is not None:
        seed = args.seed
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(f"Random seed set to {seed} for reproducibility.")
    else:
        print("No random seed specified; results will be non-deterministic.")

    ref_data = None
    if args.reference:
        ref_data = dict(np.load(args.reference))
        print(f"Loaded reference from {args.reference}")

    tag = f"{int(args.Q_x0)}{int(args.Q_x1)}_{args.mode}_{args.vacuum_mode}_SN{args.quad_order_phi}_NIN{args.n_interior}_HID{args.n_hidden}_BSR{int(args.boundary_sample_ratio*100)}_LR{int(args.lr*10000)}_Dta{int(args.delta*100)}_SEED{args.seed}"
    save_dir = f"{tag}"
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f" 1D Fixed-Source PINN v2 (Enhanced Diagnostics)")
    print(f" Mode: {args.mode} | Vacuum: {args.vacuum_mode}")
    print(f" SN Order: {args.quad_order_phi} | Eval Order: {args.quad_order_eval}")
    print(f" Reference: {args.reference if args.reference else 'None'}")
    print(f"{'=' * 70}")

    case_name = "rls"
    trainer = UnifiedTrainer1D(
        mode=args.mode,
        bc_x0=args.bc_x0,
        bc_x1=args.bc_x1,
        sigma_t=args.sigma_t,
        sigma_s=args.sigma_s,
        Q_x0=args.Q_x0,
        Q_x1=args.Q_x1,
        delta=args.delta,
        n_mu_rand=args.n_mu_rand,
        quad_order_phi=args.quad_order_phi,
        quad_order_eval=args.quad_order_eval,
        n_interior=args.n_interior,
        n_bc_per_face=args.n_bc_per_face,
        n_hidden = args.n_hidden,
        lr=args.lr,
        save_every=args.save_every,
        boundary_sample_ratio=args.boundary_sample_ratio,
        vacuum_mode=args.vacuum_mode,
        eval_every=args.eval_every,
        epochs = args.epochs
    )

    history, snapshots = trainer.run_and_collect(
        args.epochs, save_dir, case_name, ref_data=ref_data
    )

    # 保存历史 + 快照
    save_dict = {
        'epoch': np.array(history['epoch']),
        'leakage': np.array(history['leakage']),
        'loss': np.array(history['loss']),
        'loss_pde': np.array(history['loss_pde']),
        'loss_bc': np.array(history['loss_bc']),
        'loss_bc_vac': np.array(history['loss_bc_vac']),
        'loss_bc_ref': np.array(history['loss_bc_ref']),
        'vac_violation_max': np.array(history['vac_violation_max']),
        'vac_violation_mean': np.array(history['vac_violation_mean']),
        'ref_violation_max': np.array(history['ref_violation_max']),
        'ref_violation_mean': np.array(history['ref_violation_mean']),
        'J_left': np.array(history['J_left']),
        'J_right': np.array(history['J_right']),
        'flux_rmse': np.array(history['flux_rmse']),
        'flux_rel_rmse': np.array(history['flux_rel_rmse']),
        'flux_x': snapshots['flux_x'],
        'flux_x_coord': snapshots['flux_x_coord'],
        'pde_res_x': snapshots['pde_res_x'],
        'pde_res_val': snapshots['pde_res_val'],
    }
    # 边界角通量需要单独保存（字典结构）
    npz_path = os.path.join(save_dir, f"{case_name}.npz")
    np.savez(npz_path, **save_dict)
    # 角通量单独存为npz子文件
    ang_path = os.path.join(save_dir, f"{case_name}_angular.npz")
    np.savez(ang_path,
             **{f"{k}_mu": v[0] for k, v in snapshots['psi_vac'].items()},
             **{f"{k}_psi": v[1] for k, v in snapshots['psi_vac'].items()},
             **{f"{k}_mu": v[0] for k, v in snapshots['psi_ref'].items()},
             **{f"{k}_psi": v[1] for k, v in snapshots['psi_ref'].items()})
    print(f" 📊 Results saved: {npz_path}")
    print(f" 📊 Angular flux saved: {ang_path}")


if __name__ == "__main__":
    main()
