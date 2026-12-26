#!/usr/bin/env python3
"""
train_eigenvalue_1d.py — 1D单群单材料本征值中子输运 PINN
支持两种 k_eff 求解模式:
  1) 'trainable' : k_eff 作为可学习参数与网络联合优化
  2) 'iterative'  : 源迭代外迭代（Power Iteration），k_eff 由中子平衡更新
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


class UnifiedTrainer1D_Eigenvalue:
    def __init__(self, mode, bc_x0, bc_x1,
                 sigma_t, sigma_s, nu_sigma_f,
                 delta=0.05, fourier_dim=64,
                 n_mu_rand=0, quad_order_phi=16, quad_order_eval=128,
                 n_interior=4000, n_bc_per_face=1000, n_hidden=256,
                 lr=1e-3, grad_clip=5.0, save_every=5000,
                 boundary_sample_ratio=0.1, vacuum_mode='mask',
                 eval_every=200,
                 keff_mode='iterative', keff_init=1.0,
                 keff_delay=1000, keff_update_freq=500, keff_damping=0.1,
                 norm_weight=1.0,epochs = 40000):

        self.mode = mode
        self.is_hard = (mode == 'all_hard')
        self.is_all_soft = (mode == 'all_soft')
        self.vacuum_mode = vacuum_mode
        self.apply_vacuum_hard = (mode == 'all_hard')

        use_reflective_hard = (mode in ['all_hard', 'vac_soft'])
        self.model = PsiNet1D(
            bc_x0, bc_x1, delta=delta, fourier_dim=fourier_dim,
            vacuum_mode=vacuum_mode, use_reflective_hard=use_reflective_hard,
            n_hidden=n_hidden
        ).to(device)

        self.bc_cfg = {"x0": bc_x0, "x1": bc_x1}
        self.bc_x0 = bc_x0
        self.bc_x1 = bc_x1

        self.sigma_t = sigma_t
        self.sigma_s = sigma_s
        self.nu_sigma_f = nu_sigma_f
        self.sigma_a = sigma_t - sigma_s  # 吸收截面
        self.delta = delta
        self.grad_clip = grad_clip
        self.save_every = save_every
        self.boundary_sample_ratio = boundary_sample_ratio
        self.eval_every = eval_every
        self.norm_weight = norm_weight



        # 角度离散
        self.n_mu_rand = n_mu_rand
        self.mu_phi, self.w_phi = generate_gauss_quadrature(quad_order_phi, device)
        self.n_phi = len(self.mu_phi)

        self.mu_eval, self.w_eval = generate_gauss_quadrature(quad_order_eval, device)
        self.n_eval = len(self.mu_eval)

        self.n_interior = n_interior
        self.n_bc_per_face = n_bc_per_face

        # k_eff 模式
        self.keff_mode = keff_mode
        if keff_mode == 'trainable':
            self.k_eff = torch.nn.Parameter(torch.tensor(keff_init, dtype=torch.float32, device=device))
        else:
            self.k_eff = torch.tensor(keff_init, dtype=torch.float32, device=device)
            self.phi_old = None
            self.keff_delay = keff_delay
            self.keff_update_freq = keff_update_freq
            self.keff_damping = keff_damping

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        # 如果k_eff可训练，需要加入优化器
        if keff_mode == 'trainable':
            self.optimizer.add_param_group({'params': [self.k_eff], 'lr': lr * 0.1})  # k_eff学习率稍低

        self.epochs = epochs
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.epochs, eta_min=1e-6
        )
        self.x_eval = torch.linspace(0, 1, 200, device=device)


    # ── 采样 ──
    def _sample_interior(self):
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

    # ── 归一化通量插值（iterative模式用） ──
    def _interp_phi_old(self, x):
        if self.phi_old is None:
            return torch.ones_like(x)
        x_eval = self.x_eval
        phi_old = self.phi_old
        x_clamped = torch.clamp(x, 0, 1)
        idx = (x_clamped * (len(x_eval) - 1)).long()
        idx = torch.clamp(idx, 0, len(x_eval) - 2)
        dx = x_eval[1] - x_eval[0]
        t = (x_clamped - x_eval[idx]) / dx
        return phi_old[idx] * (1.0 - t) + phi_old[idx + 1] * t

    # ── PDE 损失 ──
    def _compute_pde_loss(self, x):
        N_pts = x.shape[0]
        n_sn = self.n_phi
        n_rand = self.n_mu_rand
        n_total = n_sn + n_rand

        mu_sn = self.mu_phi.repeat(N_pts)
        if n_rand > 0:
            mu_rand = (torch.rand(N_pts, n_rand, device=device) * 2 - 1).reshape(-1)
            mu_all = torch.cat([mu_sn, mu_rand])
        else:
            mu_all = mu_sn

        x_all = x.repeat_interleave(n_total).requires_grad_(True)
        psi_all = self.model(x_all, mu_all, apply_vacuum=self.apply_vacuum_hard)

        psi_sn = psi_all[:N_pts * n_sn].reshape(N_pts, n_sn)
        phi = torch.sum(psi_sn * self.w_phi.unsqueeze(0), dim=1)

        grads = torch.autograd.grad(
            psi_all, x_all,
            grad_outputs=torch.ones_like(psi_all),
            create_graph=True
        )[0]

        stream = mu_all * grads
        absorption = self.sigma_t * psi_all

        # 源项：散射 + 裂变
        if self.keff_mode == 'iterative':
            phi_old_x = self._interp_phi_old(x)
            # 统一使用 phi_old：散射 + 裂变都固定
            source = (self.sigma_s * phi_old_x.repeat_interleave(n_total) +
                      self.nu_sigma_f * phi_old_x.repeat_interleave(n_total) / self.k_eff) / 2.0
        else:
            source = (self.sigma_s * phi.repeat_interleave(n_total) +
                      self.nu_sigma_f * phi.repeat_interleave(n_total) / self.k_eff) / 2.0

        residual = stream + absorption - source
        loss_pde = (residual ** 2).mean()
        return loss_pde, phi

    # ── 归一化损失（trainable模式必须） ──
    def _compute_normalization_loss(self):
        with torch.no_grad():
            x_norm = torch.linspace(0, 1, 200, device=device)
        phi_norm = self._evaluate_scalar_flux(x_norm)
        # 梯形法则积分
        integral = torch.trapz(phi_norm, x_norm)
        return (integral - 1.0) ** 2

    # ── 真空 BC 损失 ──
    def _compute_vacuum_bc_loss(self):
        if self.apply_vacuum_hard:
            return torch.tensor(0.0, device=device)

        bc_loss = torch.tensor(0.0, device=device)
        n_bc = self.n_bc_per_face

        for face, val in self.bc_cfg.items():
            if val != 'V': continue
            x_s = (torch.zeros(n_bc, device=device) if face == 'x0' else torch.ones(n_bc, device=device))

            if self.n_mu_rand > 0:
                if face == 'x0':
                    mu_angles = torch.rand(n_bc, self.n_mu_rand, device=device)
                else:
                    mu_angles = torch.rand(n_bc, self.n_mu_rand, device=device) * (-1.0)
                n_ang = self.n_mu_rand
            else:
                mask = self.mu_phi > 0 if face == 'x0' else self.mu_phi < 0
                mu_in = self.mu_phi[mask]
                if len(mu_in) == 0: continue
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
            if val != 'R': continue
            x_s = (torch.zeros(n_bc, device=device) if face == 'x0' else torch.ones(n_bc, device=device))

            if self.n_mu_rand > 0:
                mu_angles = torch.rand(n_bc, self.n_mu_rand, device=device)
                n_ang = self.n_mu_rand
            else:
                mask = self.mu_phi > 0
                mu_pos = self.mu_phi[mask]
                if len(mu_pos) == 0: continue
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

    # ── 源迭代：更新 k_eff 与 phi_old ──
    def _update_keff_iterative(self, epoch):
        if self.keff_mode != 'iterative':
            return
        if epoch < self.keff_delay or epoch % self.keff_update_freq != 0:
            return

        with torch.no_grad():
            phi_eval = self._evaluate_scalar_flux(self.x_eval)
            phi_eval_nonneg = torch.clamp(phi_eval, min=0.0)
            phi_mean = phi_eval_nonneg.mean().clamp(min=1e-6)

            # 归一化到 mean=1，保存为下一轮固定源
            phi_norm = phi_eval_nonneg / phi_mean
            self.phi_old = phi_norm.detach()

            # 泄漏率
            J_leak = self._compute_leakage()

            # 更新 k_eff
            production = self.nu_sigma_f * phi_mean
            loss_rate = self.sigma_a * phi_mean + J_leak

            if loss_rate > 1e-12:
                k_new = production / loss_rate
                self.k_eff.data.lerp_(k_new, self.keff_damping)
                print(f"  [k-eff] ep={epoch:5d} | phi_mean={phi_mean.item():.3e} | "
                      f"k_new={k_new.item():.5f} | k_eff={self.k_eff.item():.5f}")

    # ── 边界 Violation ──
    def _compute_boundary_violation(self):
        with torch.no_grad():
            n_sample = 400
            vac_max, vac_mean, n_vac = 0.0, 0.0, 0
            for face, val in self.bc_cfg.items():
                if val != 'V': continue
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
                if val != 'R': continue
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

    # ── 边界中子流 ──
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

    # ── 标量通量 ──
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

    # ── 泄漏率 ──
    def _compute_leakage(self):
        with torch.no_grad():
            J_leak = torch.tensor(0.0, device=device)
            n_bc = 500
            for face, val in self.bc_cfg.items():
                if val != 'V': continue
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

    # ── 与参考解对比 ──
    def _compute_flux_rmse(self, ref_data):
        if ref_data is None:
            return None, None, None
        with torch.no_grad():
            x_ref = torch.tensor(ref_data['x'], dtype=torch.float32, device=device)
            phi_ref = torch.tensor(ref_data['scalar_flux'], dtype=torch.float32, device=device)
            phi_ref = phi_ref/torch.mean(phi_ref)
            
            phi_pinn = self._evaluate_scalar_flux(x_ref)
            rmse = torch.sqrt(((phi_pinn - phi_ref) ** 2).mean()).item()
            rel_rmse = (torch.abs(phi_pinn - phi_ref) / (torch.abs(phi_ref) + 1e-12)).mean().item()

            keff_ref = ref_data.get('keff', None)
            keff_err = abs(self.k_eff.item() - keff_ref) / keff_ref if keff_ref else None
            return rmse, rel_rmse, keff_err

    # ── 边界角通量快照 ──
    def _get_boundary_angular_flux(self):
        with torch.no_grad():
            psi_vac = {}
            for face, val in self.bc_cfg.items():
                if val != 'V': continue
                x_b = 0.0 if face == 'x0' else 1.0
                x_s = torch.full((self.n_eval,), x_b, device=device)
                mu = self.mu_eval
                psi = self.model(x_s, mu, apply_vacuum=self.apply_vacuum_hard)
                psi_vac[face] = (mu.cpu().numpy(), psi.cpu().numpy())

            psi_ref = {}
            for face, val in self.bc_cfg.items():
                if val != 'R': continue
                x_b = 0.0 if face == 'x0' else 1.0
                x_s = torch.full((self.n_eval,), x_b, device=device)
                mu = self.mu_eval
                psi = self.model(x_s, mu, apply_vacuum=self.apply_vacuum_hard)
                psi_ref[face] = (mu.cpu().numpy(), psi.cpu().numpy())
            return psi_vac, psi_ref

    # ── 标量通线 ──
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
            'k_eff': self.k_eff.item(),
        }
        if self.keff_mode == 'iterative' and self.phi_old is not None:
            checkpoint['phi_old'] = self.phi_old.cpu().numpy()
        torch.save(checkpoint, filepath)
        print(f" 💾 Checkpoint saved: {filepath}")

    # ── 主训练循环 ──
    def run_and_collect(self, epochs, save_dir, case_name, ref_data=None):
        history = {
            'epoch': [], 'k_eff': [], 'leakage': [],
            'loss': [], 'loss_pde': [], 'loss_bc': [], 'loss_norm': [],
            'loss_bc_vac': [], 'loss_bc_ref': [],
            'vac_violation_max': [], 'vac_violation_mean': [],
            'ref_violation_max': [], 'ref_violation_mean': [],
            'J_left': [], 'J_right': [],
            'flux_rmse': [], 'flux_rel_rmse': [], 'keff_err': []
        }

        for epoch in range(epochs + 1):
            self.optimizer.zero_grad()

            # 源迭代更新（iterative模式）
            self._update_keff_iterative(epoch)

            x = self._sample_interior()
            loss_pde, phi = self._compute_pde_loss(x)

            if not self.is_hard:
                loss_bc = self._compute_vacuum_bc_loss() + \
                          (self._compute_reflective_bc_loss() if self.is_all_soft else 0.0)
            else:
                loss_bc = torch.tensor(0.0, device=device)

            # 归一化损失（trainable模式）
            loss_norm = torch.tensor(0.0, device=device)
            if self.keff_mode == 'trainable':
                loss_norm = (torch.mean(phi)-1.0)**2

            loss = loss_pde + 100*loss_bc + 10 * loss_norm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            self.scheduler.step()

            do_eval = (epoch % self.eval_every == 0) or (epoch == epochs)
            do_log = (epoch % 50 == 0)

            if do_eval or do_log:
                vac_max, vac_mean, ref_max, ref_mean = self._compute_boundary_violation()
                J_left, J_right = self._compute_boundary_currents()
                rmse, rel_rmse, keff_err = self._compute_flux_rmse(ref_data)

                if do_eval:
                    history['epoch'].append(epoch)
                    history['k_eff'].append(self.k_eff.item())
                    history['leakage'].append(self._compute_leakage())
                    history['loss'].append(loss.item())
                    history['loss_pde'].append(loss_pde.item())
                    history['loss_bc'].append(loss_bc.item())
                    history['loss_norm'].append(loss_norm.item())
                    history['loss_bc_vac'].append(self._compute_vacuum_bc_loss().item() if not self.is_hard else 0.0)
                    history['loss_bc_ref'].append(self._compute_reflective_bc_loss().item() if self.is_all_soft else 0.0)
                    history['vac_violation_max'].append(vac_max)
                    history['vac_violation_mean'].append(vac_mean)
                    history['ref_violation_max'].append(ref_max)
                    history['ref_violation_mean'].append(ref_mean)
                    history['J_left'].append(J_left if J_left is not None else 0.0)
                    history['J_right'].append(J_right if J_right is not None else 0.0)
                    history['flux_rmse'].append(rmse if rmse is not None else 0.0)
                    history['flux_rel_rmse'].append(rel_rmse if rel_rmse is not None else 0.0)
                    history['keff_err'].append(keff_err if keff_err is not None else 0.0)

                if do_log:
                    lr_now = self.optimizer.param_groups[0]['lr']
                    parts = [f"ep:{epoch:5d}", f"k:{self.k_eff.item():.5f}",
                             f"loss:{loss.item():.3e}", f"pde:{loss_pde.item():.3e}",f"norm:{loss_norm.item():.3e}",
                             f"bc:{loss_bc.item():.3e}", f"vac_v:{vac_max:.3e}",
                             f"lr:{lr_now:.1e}"]
                    print(" " + " ".join(parts))

            if self.save_every > 0 and epoch > 0 and epoch % self.save_every == 0:
                ckpt_path = os.path.join(save_dir, f"{case_name}_ckpt_ep{epoch}.pt")
                self.save_checkpoint(ckpt_path, epoch, history)

        x_coord, phi_norm = self._eval_flux_line()
        psi_vac, psi_ref = self._get_boundary_angular_flux()

        snapshots = {
            'flux_x': phi_norm,
            'flux_x_coord': x_coord,
            'psi_vac': psi_vac,
            'psi_ref': psi_ref,
        }

        final_ckpt = os.path.join(save_dir, f"{case_name}_final_ckpt.pt")
        self.save_checkpoint(final_ckpt, epochs, history)

        return history, snapshots


def main():
    parser = argparse.ArgumentParser(description='1D Eigenvalue Neutron Transport PINN')
    parser.add_argument('--mode', type=str, required=True, choices=['all_hard', 'all_soft'])
    parser.add_argument('--vacuum_mode', type=str, default='buffer', choices=['mask', 'buffer'])

    # 物理参数（本征值问题）
    parser.add_argument('--sigma_t', type=float, default=1.0)
    parser.add_argument('--sigma_s', type=float, default=0.7)
    parser.add_argument('--nu_sigma_f', type=float, default=0.8,
                        help='Nu times sigma_f, must satisfy nu*sigma_f > sigma_a for criticality')
    parser.add_argument('--bc_x0', type=str, default="R", choices=['V', 'R'])
    parser.add_argument('--bc_x1', type=str, default="V", choices=['V', 'R'])

    # k_eff 模式
    parser.add_argument('--keff_mode', type=str, default='iterative', choices=['trainable', 'iterative'])
    parser.add_argument('--keff_init', type=float, default=1.0)
    parser.add_argument('--keff_delay', type=int, default=1000)
    parser.add_argument('--keff_update_freq', type=int, default=1000)
    parser.add_argument('--keff_damping', type=float, default=0.2)
    parser.add_argument('--norm_weight', type=float, default=1.0,
                        help='Weight for normalization loss (trainable mode only)')

    parser.add_argument('--epochs', type=int, default=45000)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--delta', type=float, default=0.02)
    parser.add_argument('--n_interior', type=int, default=4000)
    parser.add_argument('--n_bc_per_face', type=int, default=1000)
    parser.add_argument('--n_hidden', type=int, default=256)

    parser.add_argument('--n_mu_rand', type=int, default=0)
    parser.add_argument('--quad_order_phi', type=int, default=16)
    parser.add_argument('--quad_order_eval', type=int, default=16)

    parser.add_argument('--boundary_sample_ratio', type=float, default=0.1)
    parser.add_argument('--save_every', type=int, default=50000)
    parser.add_argument('--eval_every', type=int, default=200)
    parser.add_argument('--reference', type=str, default="openmc_CASE2_eigenvalue.npz",
                        help='Reference npz with x, scalar_flux, keff')
    parser.add_argument('--gpu', type=int, default=0, choices=[0, 1, 2,3])
    
    # 新增随机种子参数
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')

    args = parser.parse_args()

    # 设置随机种子以保证结果可复现
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    # 确保 PyTorch 的确定性行为（可选，但有助于复现）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    global device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Random seed set to: {args.seed}")

    ref_data = None
    if args.reference and os.path.exists(args.reference):
        ref_data = dict(np.load(args.reference))
        print(f"Loaded reference from {args.reference} | keff_ref={ref_data.get('keff', 'N/A')}")

    # Tag 命名（不含Q，本征值问题无外部源）
    tag = (f"EIG_{args.mode}_{args.vacuum_mode}_SN{args.quad_order_phi}_"
           f"NIN{args.n_interior}_HID{args.n_hidden}_BSR{int(args.boundary_sample_ratio*100)}_"
           f"LR{int(args.lr*10000)}_Dta{int(args.delta*100)}_"
           f"K{args.keff_mode[:3]}{int(args.keff_init*100)}_SEED{args.seed}")
    save_dir = f"{tag}"
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f" 1D Eigenvalue PINN | Mode: {args.mode} | Vacuum: {args.vacuum_mode}")
    print(f" keff_mode: {args.keff_mode} | sigma_t={args.sigma_t} | sigma_s={args.sigma_s} | nu_sigma_f={args.nu_sigma_f}")
    print(f"{'=' * 70}")

    case_name = "rls"
    trainer = UnifiedTrainer1D_Eigenvalue(
        mode=args.mode,
        bc_x0=args.bc_x0,
        bc_x1=args.bc_x1,
        sigma_t=args.sigma_t,
        sigma_s=args.sigma_s,
        nu_sigma_f=args.nu_sigma_f,
        delta=args.delta,
        n_mu_rand=args.n_mu_rand,
        quad_order_phi=args.quad_order_phi,
        quad_order_eval=args.quad_order_eval,
        n_interior=args.n_interior,
        n_bc_per_face=args.n_bc_per_face,
        n_hidden=args.n_hidden,
        lr=args.lr,
        save_every=args.save_every,
        boundary_sample_ratio=args.boundary_sample_ratio,
        vacuum_mode=args.vacuum_mode,
        eval_every=args.eval_every,
        keff_mode=args.keff_mode,
        keff_init=args.keff_init,
        keff_delay=args.keff_delay,
        keff_update_freq=args.keff_update_freq,
        keff_damping=args.keff_damping,
        norm_weight=args.norm_weight,
        epochs = args.epochs
    )

    history, snapshots = trainer.run_and_collect(
        args.epochs, save_dir, case_name, ref_data=ref_data
    )

    save_dict = {
        'epoch': np.array(history['epoch']),
        'k_eff': np.array(history['k_eff']),
        'leakage': np.array(history['leakage']),
        'loss': np.array(history['loss']),
        'loss_pde': np.array(history['loss_pde']),
        'loss_bc': np.array(history['loss_bc']),
        'loss_norm': np.array(history['loss_norm']),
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
        'keff_err': np.array(history['keff_err']),
        'flux_x': snapshots['flux_x'],
        'flux_x_coord': snapshots['flux_x_coord'],
    }
    npz_path = os.path.join(save_dir, f"{case_name}.npz")
    np.savez(npz_path, **save_dict)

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
