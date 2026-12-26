#!/usr/bin/env python3
"""
compare_four_modes.py — 四种训练模式对比分析 (2×4 子组图)
PDF 学术发表优化版：统一顶部图例，刻度朝内，内部左上角序号，Reference 标注规范
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ==================== 全局学术风格配置 ====================
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
rcParams['font.size'] = 10
rcParams['axes.unicode_minus'] = False
rcParams['mathtext.fontset'] = 'stix'
rcParams['figure.dpi'] = 150
rcParams['savefig.dpi'] = 300
rcParams['axes.linewidth'] = 0.8
rcParams['xtick.major.width'] = 0.8
rcParams['ytick.major.width'] = 0.8
rcParams['xtick.direction'] = 'in'
rcParams['ytick.direction'] = 'in'
rcParams['xtick.top'] = True
rcParams['ytick.right'] = True
rcParams['axes.grid'] = True
rcParams['grid.alpha'] = 0.3
rcParams['grid.linestyle'] = '--'

SEEDS = [10, 20, 30, 40, 60, 70, 80, 90]
MODE_CONFIG = [
    ('all_hard', 'mask', 'all_hard_mask', '#1f77b4', '-', 1.8, "hard(mask)"),
    ('all_hard', 'buffer', 'all_hard_buffer', '#ff7f0e', '--', 1.8, "hard(buffer)"),
    ('all_soft', 'mask', 'all_soft_mask', '#2ca02c', '-.', 1.8, "soft"),
]

def add_panel_label(ax, label, x=-0.25, y=1.05):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=15, fontweight='bold',
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='square,pad=0.2', facecolor='white', edgecolor='none', alpha=0.7))

def build_tag(Q0=1.0, Q1=1.0, mode='all_soft', vacuum_mode='mask', SN=16, NIN=4000, HID=256, BSR=0.1, lr=1e-3, delta=0.05, seed=None):
    tag = (f"{int(Q0)}{int(Q1)}_{mode}_{vacuum_mode}_SN{SN}_NIN{NIN}_HID{HID}_"
           f"BSR{int(BSR * 100)}_LR{int(lr * 10000)}_Dta{int(delta * 100)}")
    if seed is not None: tag += f"_SEED{seed}"
    return tag

def load_npz(tag, base_dir, fname='rls.npz'):
    path = os.path.join(base_dir, tag, fname)
    return dict(np.load(path)) if os.path.exists(path) else None

def load_multi_seed(tag_base, seeds, base_dir, fname='rls.npz'):
    data_list = []
    for seed in seeds:
        tag = f"{tag_base}_SEED{seed}"
        d = load_npz(tag, base_dir, fname)
        if d is not None: data_list.append(d)
    return data_list

def compute_mean_std_curves(data_list, key):
    valid = [d for d in data_list if key in d]
    if not valid: return None, None, None
    epochs = valid[0]['epoch']
    arr = np.array([d[key] for d in valid])
    return epochs, np.mean(arr, axis=0), np.std(arr, axis=0)

def compute_mean_std_scalar(data_list, key):
    vals = [d[key][-1] for d in data_list if key in d and len(d[key]) > 0]
    return (np.mean(vals), np.std(vals)) if vals else (None, None)

def compute_mean_std_final_flux(data_list):
    fluxes = [d['flux_x'] for d in data_list if 'flux_x' in d]
    if not fluxes: return None, None, None
    arr = np.array(fluxes)
    coord = data_list[0]['flux_x_coord'] if 'flux_x_coord' in data_list[0] else np.linspace(0, 1, len(arr[0]))
    return coord, np.mean(arr, axis=0), np.std(arr, axis=0)

def compute_mean_std_residual(data_list):
    res_vals = [d['pde_res_val'] for d in data_list if 'pde_res_val' in d]
    res_xs = [d['pde_res_x'] for d in data_list if 'pde_res_x' in d]
    if not res_vals: return None, None, None
    arr = np.array(res_vals)
    return res_xs[0], np.mean(arr, axis=0), np.std(arr, axis=0)

def main():
    #ref_path = "openmc_case1A_RV_11.npz"
    ref_path = "sn32_reference.npz"
    
    ref_data = None
    if ref_path and os.path.exists(ref_path):
        ref_data = dict(np.load(ref_path))
        
    base_dir = "."
    args_Q0, args_Q1 = 1.0, 1.0
    args_SN, args_NIN, args_HID = 16, 4000, 256
    args_BSR, args_lr, args_delta = 0.1, 5e-4, 0.02

    mode_data, mode_ang_data = {}, {}
    for mode, vacuum_mode, label, color, ls, lw, _ in MODE_CONFIG:
        tag_base = build_tag(args_Q0, args_Q1, mode, vacuum_mode, args_SN, args_NIN, args_HID, args_BSR, args_lr, args_delta, seed=None)
        mode_data[label] = load_multi_seed(tag_base, SEEDS, base_dir, 'rls.npz')
        mode_ang_data[label] = load_multi_seed(tag_base, SEEDS, base_dir, 'rls_angular.npz')

    # ============================================================
    # 新增：输出四种模式的统计误差分析
    # ============================================================
    print("=" * 70)
    print("四种训练模式的平均误差统计 (基于 {} 个随机种子)".format(len(SEEDS)))
    print("=" * 70)
    
    # 获取参考 keff 值
    ref_keff = None
    if ref_data is not None and 'keff' in ref_data:
        ref_keff = float(ref_data['keff'])
        print(f"参考 keff (OpenMC): {ref_keff:.6f}")
    elif ref_data is not None and 'k_eff' in ref_data:
        ref_keff = float(ref_data['k_eff'])
        print(f"参考 keff (OpenMC): {ref_keff:.6f}")
    else:
        print("警告: 未找到参考 keff 值，keff 误差将显示为 N/A")
    
    print("-" * 70)
    print(f"{'模式':<20} {'keff误差(pcm)':<18} {'通量RMSE(%)':<18} {'通量最大误差(%)':<18}")
    print("-" * 70)
    
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        data_list = mode_data[label]
        
        # 1. keff 误差 (pcm)
        keff_err_mean, keff_err_std = None, None
        if ref_keff is not None:
            keff_vals = []
            for d in data_list:
                if 'keff' in d and len(d['keff']) > 0:
                    keff_final = float(d['keff'][-1])
                    keff_err_pcm = abs(keff_final - ref_keff) * 1e5  # 转换为 pcm
                    keff_vals.append(keff_err_pcm)
                elif 'k_eff' in d and len(d['k_eff']) > 0:
                    keff_final = float(d['k_eff'][-1])
                    keff_err_pcm = abs(keff_final - ref_keff) * 1e5
                    keff_vals.append(keff_err_pcm)
            if keff_vals:
                keff_err_mean = np.mean(keff_vals)
                keff_err_std = np.std(keff_vals)
        
        # 2. 通量 RMSE (%)
        rmse_mean, rmse_std = compute_mean_std_scalar(data_list, 'flux_rel_rmse')
        if rmse_mean is not None:
            rmse_pct_mean = rmse_mean * 100
            rmse_pct_std = rmse_std * 100
        else:
            rmse_pct_mean, rmse_pct_std = None, None
        
        # 3. 通量最大误差 (%)
        max_err_mean, max_err_std = None, None
        if ref_data is not None and 'x' in ref_data and 'scalar_flux' in ref_data:
            x_ref, phi_ref = ref_data['x'], ref_data['scalar_flux']
            max_errs = []
            for d in data_list:
                if 'flux_x' in d:
                    coord = d.get('flux_x_coord', np.linspace(0, 1, len(d['flux_x'])))
                    phi_ref_interp = np.interp(coord, x_ref, phi_ref)
                    # 避免除以零
                    phi_ref_nonzero = np.where(phi_ref_interp == 0, 1e-12, phi_ref_interp)
                    rel_err = np.abs(d['flux_x'] - phi_ref_interp) / np.abs(phi_ref_nonzero)
                    max_errs.append(np.max(rel_err) * 100)  # 转换为百分比
            if max_errs:
                max_err_mean = np.mean(max_errs)
                max_err_std = np.std(max_errs)
        
        # 格式化输出
        keff_str = f"{keff_err_mean:.2f}±{keff_err_std:.2f}" if keff_err_mean is not None else "N/A"
        rmse_str = f"{rmse_pct_mean:.2f}±{rmse_pct_std:.2f}" if rmse_pct_mean is not None else "N/A"
        max_str = f"{max_err_mean:.2f}±{max_err_std:.2f}" if max_err_mean is not None else "N/A"
        
        print(f"{lbss:<20} {keff_str:<18} {rmse_str:<18} {max_str:<18}")
    
    print("-" * 70)
    print("注: keff误差 = |keff_PINN - keff_ref| × 10⁵ (pcm)")
    print("    通量RMSE  = 相对均方根误差 (%)")
    print("    通量最大误差 = 最大相对误差 (%)")
    print("=" * 70)
    # ============================================================

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    fig.subplots_adjust(top=0.88, bottom=0.11, left=0.06, right=0.97, hspace=0.45, wspace=0.32)
    
    legend_handles = []
    legend_labels = []

    # ---------- (a) Total Loss ----------
    ax = axes[0, 0]
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        epochs, mean, std = compute_mean_std_curves(mode_data[label], 'loss')
        if epochs is not None:
            line, = ax.semilogy(epochs, mean, color=color, linestyle=ls, linewidth=lw, label=lbss, alpha=0.9)
            ax.fill_between(epochs, np.maximum(mean - std, 1e-12), mean + std, color=color, alpha=0.15)
            if len(legend_handles) < len(MODE_CONFIG):
                legend_handles.append(line)
                legend_labels.append(lbss)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss')
    add_panel_label(ax, "(a)")

    # ---------- (b) Vacuum Violation ----------
    ax = axes[0, 1]
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        epochs, mean, std = compute_mean_std_curves(mode_data[label], 'vac_violation_mean')
        if epochs is not None:
            ax.semilogy(epochs, mean, color=color, linestyle=ls, linewidth=lw, alpha=0.9)
            ax.fill_between(epochs, np.maximum(mean - std, 1e-16), mean + std, color=color, alpha=0.15)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Vacuum Violation (mean)')
    ax.axhline(y=1e-6, color='k', linestyle='--', linewidth=0.8, alpha=0.5)
    add_panel_label(ax, "(b)")

    # ---------- (c) Reflective Violation ----------
    ax = axes[0, 2]
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        epochs, mean, std = compute_mean_std_curves(mode_data[label], 'ref_violation_mean')
        if epochs is not None:
            ax.semilogy(epochs, mean, color=color, linestyle=ls, linewidth=lw, alpha=0.9)
            ax.fill_between(epochs, np.maximum(mean - std, 1e-16), mean + std, color=color, alpha=0.15)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Reflective Violation (mean)')
    ax.axhline(y=1e-6, color='k', linestyle='--', linewidth=0.8, alpha=0.5)
    add_panel_label(ax, "(c)")

    # ---------- (d) Scalar Flux Distribution ----------
    ax = axes[0, 3]
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        coord, mean, std = compute_mean_std_final_flux(mode_data[label])
        if coord is not None:
            ax.plot(coord, mean, color=color, linestyle=ls, linewidth=lw, alpha=0.9)
            ax.fill_between(coord, mean - std, mean + std, color=color, alpha=0.12)
    if ref_data is not None and 'x' in ref_data and 'scalar_flux' in ref_data:
        ref_line, = ax.plot(ref_data['x'], ref_data['scalar_flux'], 'k-', linewidth=2.5, label='Reference', zorder=10)
        legend_handles.append(ref_line)
        legend_labels.append('Reference')
    ax.set_xlabel('x')
    ax.set_ylabel(r'$\phi(x)$')
    add_panel_label(ax, "(d)")

    # ---------- (e) Relative Error Distribution ----------
    ax = axes[1, 0]
    if ref_data is not None and 'x' in ref_data and 'scalar_flux' in ref_data:
        x_ref, phi_ref = ref_data['x'], ref_data['scalar_flux']
        for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
            fluxes = [d['flux_x'] for d in mode_data[label] if 'flux_x' in d]
            if not fluxes: continue
            arr = np.array(fluxes)
            mean_flux, std_flux = np.mean(arr, axis=0), np.std(arr, axis=0)
            coord = mode_data[label][0].get('flux_x_coord', np.linspace(0, 1, len(mean_flux)))
            phi_ref_interp = np.interp(coord, x_ref, phi_ref)
            ax.semilogy(coord, np.abs(mean_flux - phi_ref_interp), color=color, linestyle=ls, linewidth=lw, alpha=0.9)
            ax.fill_between(coord, np.maximum(np.abs(mean_flux - std_flux - phi_ref_interp), 1e-6), 
                            np.abs(mean_flux + std_flux - phi_ref_interp), color=color, alpha=0.12)
        ax.set_xlabel('x')
        ax.set_ylabel(r'$|\phi_{PINN} - \phi_{ref}|$')
    else:
        for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
            epochs, mean, std = compute_mean_std_curves(mode_data[label], 'flux_rel_rmse')
            if epochs is not None:
                ax.semilogy(epochs, mean, color=color, linestyle=ls, linewidth=lw, alpha=0.9)
                ax.fill_between(epochs, np.maximum(mean - std, 1e-12), mean + std, color=color, alpha=0.15)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(r'$|\phi_{PINN} - \phi_{ref}| / |\phi_{ref}|$')
    add_panel_label(ax, "(e)")

    # ---------- (f) PDE Residual Profile ----------
    ax = axes[1, 1]
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        coord, mean, std = compute_mean_std_residual(mode_data[label])
        if coord is not None:
            ax.semilogy(coord, mean, color=color, linestyle=ls, linewidth=lw, alpha=0.9)
            ax.fill_between(coord, np.maximum(mean - std, 1e-12), mean + std, color=color, alpha=0.12)
    ax.set_xlabel('x')
    ax.set_ylabel('Mean |PDE Residual|')
    add_panel_label(ax, "(f)")

    # ---------- (g) RRMSE Bar Chart ----------
    ax = axes[1, 2]
    mask_mean, mask_std = compute_mean_std_scalar(mode_data['all_hard_mask'], 'flux_rel_rmse')
    buf_mean, buf_std = compute_mean_std_scalar(mode_data['all_hard_buffer'], 'flux_rel_rmse')
    categories = ['all_hard\nmask', 'all_hard\nbuffer']
    means = [m if m is not None else 0 for m in [mask_mean, buf_mean]]
    stds = [s if s is not None else 0 for s in [mask_std, buf_std]]
    bars = ax.bar(categories, np.array(means) * 100, yerr=np.array(stds) * 100,
                  color=[MODE_CONFIG[0][3], MODE_CONFIG[1][3]], edgecolor='black', capsize=5, alpha=0.85)
    for bar, hatch in zip(bars, ['', '///']): bar.set_hatch(hatch)
    ax.set_ylabel('Relative RMSE (%)')
    add_panel_label(ax, "(g)")

    # ---------- (h) Angular Flux at Vacuum BC ----------
    ax = axes[1, 3]
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        ang_list = mode_ang_data[label]
        psi_all, mu_common = [], None
        for d in ang_list:
            if 'x1_mu' in d and 'x1_psi' in d:
                if mu_common is None: mu_common = d['x1_mu']
                psi_all.append(d['x1_psi'])
        if psi_all:
            arr = np.array(psi_all)
            mean_psi, std_psi = np.mean(arr, axis=0), np.std(arr, axis=0)
            mask = mu_common < 0
            ax.plot(mu_common[mask], mean_psi[mask], color=color, linestyle=ls, linewidth=lw, alpha=0.9)
            ax.fill_between(mu_common[mask], np.maximum(mean_psi[mask] - std_psi[mask], 0),
                            mean_psi[mask] + std_psi[mask], color=color, alpha=0.12)
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1.0)
    ax.set_xlabel(r'$\mu$ (cos$\theta$)')
    ax.set_ylabel(r'Angular Flux $\psi(x=1, \mu)$')
    add_panel_label(ax, "(h)")

    # ---------- 统一顶部图例 ----------
    fig.legend(handles=legend_handles, labels=legend_labels,
               loc='lower center', bbox_to_anchor=(0.5, 0.94), ncol=4,
               fontsize=10, frameon=True, edgecolor='black', fancybox=False)

    plt.savefig("comparison_2x4.pdf", format='pdf')
    print("[SAVED] comparison_2x4.pdf")

if __name__ == '__main__':
    main()