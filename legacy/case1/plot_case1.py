#!/usr/bin/env python3
"""
plot_case1_combined.py — CASE1 全文核心图合并版 (3×4 布局)
支持多随机种子 (SEED 10-90) 统计绘图，线型区分四种策略
同时兼容单 seed 数据（无 SEED 后缀）的 fallback 绘制
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import re
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import torch
from numpy.polynomial.legendre import leggauss

try:
    from net1d_v2 import PsiNet1D
except ImportError:
    raise ImportError("请确保 net1d_v2.py 在同级目录下，或已加入 PYTHONPATH")

rcParams['font.family'] = 'serif'
rcParams['font.size'] = 10
rcParams['figure.dpi'] = 150

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SEEDS = [10, 20, 30, 40, 50, 60, 70, 80, 90]


def generate_gauss_quadrature(order, device):
    mu, w = leggauss(order)
    return (torch.tensor(mu, dtype=torch.float32, device=device),
            torch.tensor(w, dtype=torch.float32, device=device))


def build_tag(Q0=1.0, Q1=1.0, mode='all_soft', vacuum_mode='mask',
              SN=16, NIN=4000, HID=256, BSR=0.1, lr=1e-3, delta=0.05, seed=None):
    tag = (f"{int(Q0)}{int(Q1)}_{mode}_{vacuum_mode}_SN{SN}_NIN{NIN}_HID{HID}_"
           f"BSR{int(BSR * 100)}_LR{int(lr * 10000)}_Dta{int(delta * 100)}")
    if seed is not None:
        tag += f"_SEED{seed}"
    return tag


def load_npz(tag, base_dir, fname='rls.npz'):
    path = os.path.join(base_dir, tag, fname)
    return dict(np.load(path)) if os.path.exists(path) else None


def load_angular_npz(tag, base_dir, fname='rls_angular.npz'):
    path = os.path.join(base_dir, tag, fname)
    return dict(np.load(path)) if os.path.exists(path) else None


def load_multi_seed_npz(tag_base, seeds, base_dir, fname='rls.npz'):
    """加载多个 seed 的 npz 数据（tag_base 为不带 SEED 后缀的基础 tag）"""
    data_list = []
    for seed in seeds:
        tag = f"{tag_base}_SEED{seed}"
        d = load_npz(tag, base_dir, fname)
        if d is not None:
            data_list.append(d)
    return data_list


def _parse_tag(tag):
    tag_clean = tag.split('_SEED')[0]
    parts = tag_clean.split('_')
    sn_idx = next(i for i, p in enumerate(parts) if p.startswith('SN'))
    vacuum_mode = parts[sn_idx - 1]
    mode = '_'.join(parts[1:sn_idx - 1])
    return mode, vacuum_mode


def _parse_n_hidden_from_tag(tag):
    m = re.search(r'_HID(\d+)_', tag)
    return int(m.group(1)) if m else 256


def reload_and_eval(tag, base_dir, ref_data,
                    bc_x0='R', bc_x1='V', delta=0.05,
                    fourier_dim=64, quad_order_eval=32):
    """从 rls_final_ckpt.pt 重新加载模型并计算通量分布与 RMSE"""
    ckpt_path = os.path.join(base_dir, tag, 'rls_final_ckpt.pt')
    if not os.path.exists(ckpt_path):
        return None, None, None

    mode, vacuum_mode = _parse_tag(tag)
    n_hidden = _parse_n_hidden_from_tag(tag)
    use_reflective_hard = (mode in ['all_hard', 'vac_soft'])
    apply_vacuum_hard = (mode == 'all_hard')

    model = PsiNet1D(
        bc_x0=bc_x0, bc_x1=bc_x1, delta=delta, fourier_dim=fourier_dim,
        vacuum_mode=vacuum_mode, use_reflective_hard=use_reflective_hard,
        n_hidden=n_hidden
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    mu_eval, w_eval = generate_gauss_quadrature(quad_order_eval, device)

    # 标量通量 (200点标准网格)
    with torch.no_grad():
        x_eval = torch.linspace(0, 1, 200, device=device)
        N_pts = x_eval.shape[0]
        psi_rep = model(x_eval.repeat_interleave(len(mu_eval)),
                        mu_eval.repeat(N_pts),
                        apply_vacuum=apply_vacuum_hard)
        psi_mat = psi_rep.reshape(N_pts, len(mu_eval))
        flux_x = torch.sum(psi_mat * w_eval.unsqueeze(0), dim=1).cpu().numpy()
        flux_x_coord = x_eval.cpu().numpy()

    # RMSE
    rel_rmse = None
    if ref_data is not None:
        with torch.no_grad():
            x_ref = torch.tensor(ref_data['x'], dtype=torch.float32, device=device)
            phi_ref = torch.tensor(ref_data['scalar_flux'], dtype=torch.float32, device=device)
            N_ref = x_ref.shape[0]
            psi_ref_rep = model(x_ref.repeat_interleave(len(mu_eval)),
                                mu_eval.repeat(N_ref),
                                apply_vacuum=apply_vacuum_hard)
            psi_ref_mat = psi_ref_rep.reshape(N_ref, len(mu_eval))
            phi_pinn = torch.sum(psi_ref_mat * w_eval.unsqueeze(0), dim=1)
            rel_rmse = (torch.abs(phi_pinn - phi_ref) / (torch.abs(phi_ref) + 1e-12)).mean().item()

    return flux_x, flux_x_coord, rel_rmse


def reload_and_eval_multi(tag_base, base_dir, ref_data, seeds=SEEDS, **kwargs):
    """对多个 seed 进行评估，返回通量列表、坐标、RMSE 列表"""
    flux_list = []
    rmse_list = []
    coord = None
    for seed in seeds:
        tag = f"{tag_base}_SEED{seed}"
        flux_x, flux_x_coord, rel_rmse = reload_and_eval(tag, base_dir, ref_data, **kwargs)
        if flux_x is not None:
            flux_list.append(flux_x)
            coord = flux_x_coord
        if rel_rmse is not None:
            rmse_list.append(rel_rmse)
    return flux_list, coord, rmse_list


def eval_single_or_multi(tag_base, base_dir, ref_data, seeds=SEEDS, **kwargs):
    """
    先尝试多 seed 评估；若全部失败，则回退到单 seed（不带 _SEED 后缀）。
    返回: (flux_list, coord, rmse_list, is_multi)
    """
    # 1. 尝试多 seed
    flux_list, coord, rmse_list = reload_and_eval_multi(tag_base, base_dir, ref_data, seeds=seeds, **kwargs)
    if rmse_list or flux_list:
        return flux_list, coord, rmse_list, True

    # 2. 回退单 seed
    flux_x, flux_x_coord, rel_rmse = reload_and_eval(tag_base, base_dir, ref_data, **kwargs)
    if flux_x is not None or rel_rmse is not None:
        f_list = [flux_x] if flux_x is not None else []
        r_list = [rel_rmse] if rel_rmse is not None else []
        return f_list, flux_x_coord, r_list, False

    return [], None, [], False


def compute_mean_std_curves(data_list, key):
    """计算多个曲线数据的均值和标准差（假设 epoch 数组相同）"""
    if not data_list:
        return None, None, None
    
    epochs = data_list[0]['epoch']
    curves = [d[key] for d in data_list if key in d]
    if not curves:
        return None, None, None
    
    arr = np.array(curves)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    return epochs, mean, std


def plot_case1_combined(base_dir, outdir, ref_data):
    defaults = dict(Q0=1.0, Q1=1.0, SN=16, NIN=4000, HID=256, BSR=0.1, lr=1e-3, delta=0.05)
    # 配置: (显示名, mode, vacuum_mode, 颜色, 线型, 标记)
    configs = [
        ('All-Soft', 'all_soft', 'mask', 'C1', '-', 'o'),
        ('Vac-Soft', 'vac_soft', 'mask', 'C0', '--', 's'),
        ('All-Hard(Mask)', 'all_hard', 'mask', 'C3', '-.', '^'),
        ('All-Hard(Buffer)', 'all_hard', 'buffer', 'C2', ':', 'D'),
    ]

    # 预加载所有多 seed npz
    multi_data = {}
    for label, mode, vac, color, ls, mk in configs:
        tag_base = build_tag(mode=mode, vacuum_mode=vac, **defaults)
        d_list = load_multi_seed_npz(tag_base, SEEDS, base_dir)
        if d_list:
            multi_data[label] = d_list

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle('CASE1: 1D Fixed-Source — Multi-Seed Overview & Sensitivity Analysis', 
                 fontsize=14, y=0.98)

    # ============================================================
    # 第1行: 训练动态与必要性证明
    # ============================================================

    # (0,0) Total Training Loss
    ax = axes[0, 0]
    for label, d_list in multi_data.items():
        ls = next(c[4] for c in configs if c[0] == label)
        epochs, mean, std = compute_mean_std_curves(d_list, 'loss')
        if epochs is not None:
            ax.semilogy(epochs, mean, label=label, alpha=0.9, lw=2, linestyle=ls)
            ax.fill_between(epochs, np.maximum(mean - std, 1e-12), mean + std, alpha=0.15)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss')
    ax.set_title('(a)')
    ax.set_xticks([0, 10000, 20000, 30000, 40000])
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(ls='--', alpha=0.3)

    # (0,1) All-Soft Multi-Objective Competition
    ax = axes[0, 1]
    if 'All-Soft' in multi_data:
        d_list = multi_data['All-Soft']
        epochs = d_list[0]['epoch']
        pde_arr = np.array([np.maximum(d['loss_pde'], 1e-12) for d in d_list])
        bc_v_arr = np.array([np.maximum(d['loss_bc_vac'], 1e-12) for d in d_list])
        bc_r_arr = np.array([np.maximum(d['loss_bc_ref'], 1e-12) for d in d_list])
        pde_mean = np.mean(pde_arr, axis=0)
        bc_v_mean = np.mean(bc_v_arr, axis=0)
        bc_r_mean = np.mean(bc_r_arr, axis=0)
        ax.stackplot(epochs, pde_mean, bc_v_mean, bc_r_mean,
                     labels=['PDE', 'BC-Vac', 'BC-Ref'], alpha=0.7)
        ax.plot(epochs, pde_mean, 'C0-', lw=1, alpha=0.8)
        ax.plot(epochs, pde_mean + bc_v_mean, 'C1--', lw=1, alpha=0.8)
        ax.plot(epochs, pde_mean + bc_v_mean + bc_r_mean, 'C2-.', lw=1, alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Stacked Loss')
        ax.set_title('(b)')
        ax.set_xticks([0, 10000, 20000, 30000, 40000])
        ax.legend(fontsize=8, loc='upper right')
        ax.set_yscale('log')
        ax.grid(ls='--', alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)

    # (0,2) Vacuum Boundary Violation
    ax = axes[0, 2]
    for label, d_list in multi_data.items():
        ls = next(c[4] for c in configs if c[0] == label)
        epochs, mean, std = compute_mean_std_curves(d_list, 'vac_violation_max')
        if epochs is not None:
            y_low = np.clip(mean - std, 1e-16, None)
            y_high = mean + std
            ax.semilogy(epochs, mean, label=label, alpha=0.9, lw=2, linestyle=ls)
            ax.fill_between(epochs, y_low, y_high, alpha=0.15)
    ax.axhline(1e-15, color='k', ls='--', lw=1, alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'Max $|\psi_{vac}|$')
    ax.set_title('(c)')
    ax.set_xticks([0, 10000, 20000, 30000, 40000])
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(ls='--', alpha=0.3)

    # (0,3) Reflective Boundary Violation
    ax = axes[0, 3]
    for label, d_list in multi_data.items():
        ls = next(c[4] for c in configs if c[0] == label)
        epochs, mean, std = compute_mean_std_curves(d_list, 'ref_violation_max')
        if epochs is not None:
            y_low = np.clip(mean - std, 1e-16, None)
            y_high = mean + std
            ax.semilogy(epochs, mean, label=label, alpha=0.9, lw=2, linestyle=ls)
            ax.fill_between(epochs, y_low, y_high, alpha=0.15)
    ax.axhline(1e-15, color='k', ls='--', lw=1, alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'Max $|\Delta\psi_{ref}|$')
    ax.set_title('(d)')
    ax.set_xticks([0, 10000, 20000, 30000, 40000])
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(ls='--', alpha=0.3)

    # ============================================================
    # 第2行: 策略筛选与物理验证
    # ============================================================

    # (1,0) SN Convergence — 兼容单 seed / 多 seed
    ax = axes[1, 0]
    sn_defaults = dict(Q0=1.0, Q1=1.0, NIN=4000, HID=256, BSR=0.1, lr=1e-3, delta=0.05)
    sn_orders = [2, 4, 8, 16, 32, 64]
    for label, mode, vac, color, ls, mk in configs:
        sns, rmse_means, rmse_stds = [], [], []
        for sn in sn_orders:
            tag_base = build_tag(mode=mode, vacuum_mode=vac, SN=sn, **sn_defaults)
            flux_list, coord, rmse_list, is_multi = eval_single_or_multi(
                tag_base, base_dir, ref_data, seeds=SEEDS
            )
            if rmse_list:
                sns.append(sn)
                rmse_means.append(np.mean(rmse_list))
                rmse_stds.append(np.std(rmse_list) if is_multi else 0.0)
        if sns:
            if any(s > 0 for s in rmse_stds):
                ax.errorbar(sns, rmse_means, yerr=rmse_stds, fmt=f'{mk}-', color=color,
                           label=label, markersize=4, capsize=3, alpha=0.9, linestyle=ls, lw=1.5)
            else:
                ax.plot(sns, rmse_means, f'{mk}-', color=color,
                       label=label, markersize=4, alpha=0.9, linestyle=ls, lw=1.5)
    ax.set_xlabel('SN Order')
    ax.set_ylabel('RRMSE')
    ax.set_title('(e)')
    ax.set_yscale('log')
    ax.set_xticks(sn_orders)
    ax.legend(fontsize=8)
    ax.grid(ls='--', alpha=0.3)

    # (1,1) Hard-Constraint Strategy (Mask vs Buffer)
    ax = axes[1, 1]
    labels_b, vals_mean, vals_std, colors_b, ls_b = [], [], [], [], []
    for label, mode, vac, color, ls, mk in configs:
        if 'Hard' in label:
            tag_base = build_tag(mode=mode, vacuum_mode=vac, SN=16, **sn_defaults)
            flux_list, coord, rmse_list, is_multi = eval_single_or_multi(
                tag_base, base_dir, ref_data, seeds=SEEDS
            )
            if rmse_list:
                labels_b.append(label)
                vals_mean.append(np.mean(rmse_list))
                vals_std.append(np.std(rmse_list) if is_multi else 0.0)
                colors_b.append(color)
                ls_b.append(ls)
    if labels_b:
        x_pos = np.arange(len(labels_b))
        bars = ax.bar(x_pos, vals_mean, yerr=vals_std if any(s > 0 for s in vals_std) else None,
                      color=colors_b, alpha=0.8, edgecolor='k', capsize=4)
        for bar, ls in zip(bars, ls_b):
            bar.set_linestyle(ls)
            bar.set_linewidth(1.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels_b, fontsize=8)
        ax.set_ylabel('RRMSE')
        ax.set_title('(f)')
        ax.set_yscale('log')
        ax.grid(axis='y', ls='--', alpha=0.3)

    # (1,2) Scalar Flux Distribution
    ax = axes[1, 2]
    for label, mode, vac, color, ls, mk in configs:
        tag_base = build_tag(mode=mode, vacuum_mode=vac, **defaults)
        flux_list, coord, rmse_list, is_multi = eval_single_or_multi(
            tag_base, base_dir, ref_data, seeds=SEEDS
        )
        if flux_list and coord is not None:
            arr = np.array(flux_list)
            mean = np.mean(arr, axis=0)
            std = np.std(arr, axis=0) if is_multi else np.zeros_like(mean)
            ax.plot(coord, mean, label=label, alpha=0.9, lw=2, linestyle=ls, color=color)
            ax.fill_between(coord, mean - std, mean + std, alpha=0.12, color=color)
    if ref_data is not None:
        ax.plot(ref_data['x'], ref_data['scalar_flux'], 'k--', label='Reference', lw=2)
    ax.set_xlabel('x/L')
    ax.set_ylabel(r'$\phi$')
    ax.set_title('(g)')
    ax.legend(fontsize=8)
    ax.grid(ls='--', alpha=0.3)

    # (1,3) Vacuum Boundary Angular Flux
    ax = axes[1, 3]
    for label, mode, vac, color, ls, mk in configs:
        mu_all = []
        psi_all = []
        for seed in SEEDS:
            tag = build_tag(mode=mode, vacuum_mode=vac, **defaults, seed=seed)
            ang = load_angular_npz(tag, base_dir)
            if ang is not None and 'x1_mu' in ang and 'x1_psi' in ang:
                mu = ang['x1_mu']
                psi = ang['x1_psi']
                mask = mu < 0
                mu_all.append(mu[mask])
                psi_all.append(psi[mask])
        # fallback: 尝试单 seed
        if not mu_all:
            tag_base = build_tag(mode=mode, vacuum_mode=vac, **defaults)
            ang = load_angular_npz(tag_base, base_dir)
            if ang is not None and 'x1_mu' in ang and 'x1_psi' in ang:
                mu = ang['x1_mu']
                psi = ang['x1_psi']
                mask = mu < 0
                mu_all.append(mu[mask])
                psi_all.append(psi[mask])
        if mu_all:
            mu_mean = mu_all[0]
            psi_arr = np.array(psi_all)
            psi_mean = np.mean(psi_arr, axis=0)
            psi_std = np.std(psi_arr, axis=0) if len(psi_all) > 1 else np.zeros_like(psi_mean)
            ax.plot(mu_mean, psi_mean, f'{mk}-', label=label, markersize=2, alpha=0.9,
                   lw=2, linestyle=ls, color=color)
            ax.fill_between(mu_mean, psi_mean - psi_std, psi_mean + psi_std, alpha=0.12, color=color)
    ax.axhline(0, color='k', ls='--', lw=1)
    ax.set_xlabel(r'$\mu$ (incoming)')
    ax.set_ylabel(r'$\psi(x_b,\mu)$')
    ax.set_title('(h)')
    ax.legend(fontsize=8)
    ax.grid(ls='--', alpha=0.3)

    # ============================================================
    # 第3行: 敏感性分析 (Sensitivity) — 兼容单 seed / 多 seed
    # ============================================================

    base = dict(Q0=1.0, Q1=1.0, SN=16, BSR=0.1)

    # (2,0) Hidden Dimension
    ax = axes[2, 0]
    hids = [64, 128, 256, 512]
    for label, mode, vac, color, ls, mk in configs:
        if label not in ['All-Soft', 'All-Hard(Buffer)']:
            continue
        xs, ys_mean, ys_std = [], [], []
        for h in hids:
            tag_base = build_tag(mode=mode, vacuum_mode=vac, NIN=4000, HID=h, lr=1e-3, delta=0.05, **base)
            flux_list, coord, rmse_list, is_multi = eval_single_or_multi(
                tag_base, base_dir, ref_data, seeds=SEEDS
            )
            if rmse_list:
                xs.append(h)
                ys_mean.append(np.mean(rmse_list))
                ys_std.append(np.std(rmse_list) if is_multi else 0.0)
        if xs:
            if any(s > 0 for s in ys_std):
                ax.errorbar(xs, ys_mean, yerr=ys_std, fmt=f'{mk}-', color=color,
                           label=label, markersize=5, capsize=3, alpha=0.9, linestyle=ls, lw=1.5)
            else:
                ax.plot(xs, ys_mean, f'{mk}-', color=color,
                       label=label, markersize=5, alpha=0.9, linestyle=ls, lw=1.5)
    ax.set_xlabel('Hidden Dimension')
    ax.set_ylabel('RRMSE')
    ax.set_title('(i)')
    ax.set_yscale('log')
    ax.set_xticks(hids)
    ax.legend(fontsize=8)
    ax.grid(True, which='both', ls='--', alpha=0.3)

    # (2,1) Collocation Points
    ax = axes[2, 1]
    nins = [1000, 2000, 4000, 8000]
    for label, mode, vac, color, ls, mk in configs:
        if label not in ['All-Soft', 'All-Hard(Buffer)']:
            continue
        xs, ys_mean, ys_std = [], [], []
        for n in nins:
            tag_base = build_tag(mode=mode, vacuum_mode=vac, NIN=n, HID=256, lr=1e-3, delta=0.05, **base)
            flux_list, coord, rmse_list, is_multi = eval_single_or_multi(
                tag_base, base_dir, ref_data, seeds=SEEDS
            )
            if rmse_list:
                xs.append(n)
                ys_mean.append(np.mean(rmse_list))
                ys_std.append(np.std(rmse_list) if is_multi else 0.0)
        if xs:
            if any(s > 0 for s in ys_std):
                ax.errorbar(xs, ys_mean, yerr=ys_std, fmt=f'{mk}-', color=color,
                           label=label, markersize=5, capsize=3, alpha=0.9, linestyle=ls, lw=1.5)
            else:
                ax.plot(xs, ys_mean, f'{mk}-', color=color,
                       label=label, markersize=5, alpha=0.9, linestyle=ls, lw=1.5)
    ax.set_xlabel(r'$N_{interior}(10^3)$')
    ax.set_ylabel('RRMSE')
    ax.set_title('(j)')
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.set_xticks(nins)
    ax.set_xticklabels([1, 2, 4, 8])
    ax.legend(fontsize=8)
    ax.grid(True, which='both', ls='--', alpha=0.3)

    # (2,2) Learning Rate
    ax = axes[2, 2]
    lrs = [1e-4, 5e-4, 1e-3, 5e-3]
    for label, mode, vac, color, ls, mk in configs:
        if label not in ['All-Soft', 'All-Hard(Buffer)']:
            continue
        xs, ys_mean, ys_std = [], [], []
        for lr in lrs:
            tag_base = build_tag(mode=mode, vacuum_mode=vac, NIN=4000, HID=256, lr=lr, delta=0.05, **base)
            flux_list, coord, rmse_list, is_multi = eval_single_or_multi(
                tag_base, base_dir, ref_data, seeds=SEEDS
            )
            if rmse_list:
                xs.append(lr)
                ys_mean.append(np.mean(rmse_list))
                ys_std.append(np.std(rmse_list) if is_multi else 0.0)
        if xs:
            if any(s > 0 for s in ys_std):
                ax.errorbar(xs, ys_mean, yerr=ys_std, fmt=f'{mk}-', color=color,
                           label=label, markersize=5, capsize=3, alpha=0.9, linestyle=ls, lw=1.5)
            else:
                ax.plot(xs, ys_mean, f'{mk}-', color=color,
                       label=label, markersize=5, alpha=0.9, linestyle=ls, lw=1.5)
    ax.set_xlabel(r'Learning Rate$(10^{-4})$')
    ax.set_ylabel('RRMSE')
    ax.set_title('(k)')
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.set_xticks(lrs)
    ax.set_xticklabels(['1', '5', '10', '50']) 
    ax.legend(fontsize=8)
    ax.grid(True, which='both', ls='--', alpha=0.3)

    # (2,3) Buffer Width
    ax = axes[2, 3]
    deltas = [0.02, 0.05, 0.10, 0.20]
    # Soft reference line（多 seed / 单 seed 自动兼容）
    tag_base_soft = build_tag(mode='all_soft', vacuum_mode='mask', NIN=4000, HID=256, lr=1e-3, delta=0.05, **base)
    flux_list, coord, rmse_soft_list, is_multi_soft = eval_single_or_multi(
        tag_base_soft, base_dir, ref_data, seeds=SEEDS
    )
    if rmse_soft_list:
        rmse_soft_mean = np.mean(rmse_soft_list)
        rmse_soft_std = np.std(rmse_soft_list) if is_multi_soft else 0.0
        ax.axhline(rmse_soft_mean, color='C1', ls='--', lw=2, label='All-Soft (ref)')
        if rmse_soft_std > 0:
            ax.fill_between([0.02, 0.20], rmse_soft_mean - rmse_soft_std,
                            rmse_soft_mean + rmse_soft_std, color='C1', alpha=0.1)
    xs, ys_mean, ys_std = [], [], []
    for dta in deltas:
        tag_base = build_tag(mode='all_hard', vacuum_mode='buffer', NIN=4000, HID=256, lr=1e-3, delta=dta, **base)
        flux_list, coord, rmse_list, is_multi = eval_single_or_multi(
            tag_base, base_dir, ref_data, seeds=SEEDS
        )
        if rmse_list:
            xs.append(dta)
            ys_mean.append(np.mean(rmse_list))
            ys_std.append(np.std(rmse_list) if is_multi else 0.0)
    if xs:
        if any(s > 0 for s in ys_std):
            ax.errorbar(xs, ys_mean, yerr=ys_std, fmt='D:', color='C2',
                       label='All-Hard(Buffer)', markersize=5, capsize=3, alpha=0.9, lw=1.5)
        else:
            ax.plot(xs, ys_mean, 'D:', color='C2',
                   label='All-Hard(Buffer)', markersize=5, alpha=0.9, lw=1.5)
    ax.set_xlabel(r'Buffer Width $\delta$')
    ax.set_ylabel('RRMSE')
    ax.set_title('(l)')
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    ax.grid(True, which='both', ls='--', alpha=0.3)

    # ============================================================
    # 保存
    # ============================================================
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(outdir, exist_ok=True)
    plt.savefig(f"{outdir}/fig_case1_combined.pdf", bbox_inches='tight')
    plt.savefig(f"{outdir}/fig_case1_combined.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Combined] Saved to {outdir}/fig_case1_combined.pdf")


def main():
    parser = argparse.ArgumentParser(description='Plot CASE1 combined 3x4 figure with multi-seed statistics and single-seed fallback')
    parser.add_argument('--base_dir', type=str, default='.', help='Root dir containing result folders')
    parser.add_argument('--outdir', type=str, default='figures', help='Output directory')
    parser.add_argument('--ref', type=str, default='openmc_case1A_RV_11.npz', help='OpenMC reference npz')
    args = parser.parse_args()

    ref_data = dict(np.load(args.ref)) if os.path.exists(args.ref) else None
    if ref_data:
        print(f"Loaded reference: {args.ref}")
    else:
        print(f"Warning: reference {args.ref} not found. RMSE will be unavailable.")

    plot_case1_combined(args.base_dir, args.outdir, ref_data)


if __name__ == '__main__':
    main()
