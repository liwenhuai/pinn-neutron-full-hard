#!/usr/bin/env python3
"""
compare_four_modes.py — 四种训练模式对比分析 (2×4 子组图)

四种模式（颜色 + 线型 双重区分，兼容黑白打印）:
  1. all_hard_mask   : 蓝色 实线   (—)
  2. all_hard_buffer : 橙色 虚线   (- -)
  3. all_soft_mask   : 绿色 点划线 (-.)
  4. vac_soft_mask   : 红色 点线   (:)

每种模式 9 个随机种子 (SEEDS = [10,20,...,90])

运行:
    python compare_four_modes.py --base_dir . --ref_path openmc_case1A_RV_11.npz
"""

import os
import re
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ==================== 全局配置 ====================
rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 11
rcParams['axes.titlesize'] = 12
rcParams['legend.fontsize'] = 9
rcParams['xtick.labelsize'] = 9
rcParams['ytick.labelsize'] = 9
rcParams['figure.dpi'] = 150

SEEDS = [10, 20, 30, 40, 50, 60, 70, 80, 90]

# (mode, vacuum_mode, label, color, linestyle, linewidth)
MODE_CONFIG = [
    ('all_hard', 'mask',   'all_hard_mask',   '#1f77b4', '-',  1.8, "hard(mask)"),
    ('all_hard', 'buffer', 'all_hard_buffer', '#ff7f0e', '--', 1.8, "hard(buffer)"),
    ('all_soft', 'mask',   'all_soft_mask',   '#2ca02c', '-.', 1.8, "soft"),
    #('vac_soft', 'mask',   'vac_soft_mask',   '#d62728', ':',  2.2, "hard(mask)"),
]

# ==================== 工具函数 ====================

def build_tag(Q0=1.0, Q1=1.0, mode='all_soft', vacuum_mode='mask',
              SN=16, NIN=4000, HID=256, BSR=0.1, lr=1e-3, delta=0.05, seed=None):
    tag = (f"{int(Q0)}{int(Q1)}_{mode}_{vacuum_mode}_SN{SN}_NIN{NIN}_HID{HID}_"
           f"BSR{int(BSR * 100)}_LR{int(lr * 10000)}_Dta{int(delta * 100)}")
    if seed is not None:
        tag += f"_SEED{seed}"
    return tag


def load_npz(tag, base_dir, fname='rls.npz'):
    path = os.path.join(base_dir, tag, fname)
    if os.path.exists(path):
        return dict(np.load(path))
    return None


def load_angular_npz(tag, base_dir, fname='rls_angular.npz'):
    path = os.path.join(base_dir, tag, fname)
    if os.path.exists(path):
        return dict(np.load(path))
    return None


def load_multi_seed(tag_base, seeds, base_dir, fname='rls.npz'):
    """加载多个 seed 的 npz 数据"""
    data_list = []
    for seed in seeds:
        tag = f"{tag_base}_SEED{seed}"
        d = load_npz(tag, base_dir, fname)
        if d is not None:
            data_list.append(d)
    return data_list


def compute_mean_std_curves(data_list, key):
    """计算多个曲线数据的均值和标准差（假设 epoch 数组相同）"""
    if not data_list:
        return None, None, None
    valid = [d for d in data_list if key in d]
    if not valid:
        return None, None, None
    epochs = valid[0]['epoch']
    curves = [d[key] for d in valid]
    arr = np.array(curves)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    return epochs, mean, std


def compute_mean_std_scalar(data_list, key):
    """计算某个标量最终值的 mean ± std"""
    vals = [d[key][-1] for d in data_list if key in d and len(d[key]) > 0]
    if not vals:
        return None, None
    return np.mean(vals), np.std(vals)


def compute_mean_std_final_flux(data_list):
    """计算最终标通量 flux_x 的 mean ± std"""
    fluxes = [d['flux_x'] for d in data_list if 'flux_x' in d]
    if not fluxes:
        return None, None, None
    arr = np.array(fluxes)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    coord = data_list[0]['flux_x_coord'] if 'flux_x_coord' in data_list[0] else np.linspace(0, 1, len(mean))
    return coord, mean, std


def compute_mean_std_residual(data_list):
    """计算最终 PDE 残差分布的 mean ± std"""
    res_vals = [d['pde_res_val'] for d in data_list if 'pde_res_val' in d]
    res_xs = [d['pde_res_x'] for d in data_list if 'pde_res_x' in d]
    if not res_vals:
        return None, None, None
    arr = np.array(res_vals)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    coord = res_xs[0] if res_xs else np.linspace(0, 1, len(mean))
    return coord, mean, std


# ==================== 主程序 ====================

def main():
    parser = argparse.ArgumentParser(description='Compare four training modes (2x4 subplot)')
    parser.add_argument('--base_dir', type=str, default='.',
                        help='Base directory containing mode folders')
    parser.add_argument('--ref_path', type=str, default="openmc_case1A_RV_11.npz",
                        help='Path to OpenMC reference .npz (must contain x and scalar_flux)')
    parser.add_argument('--output', type=str, default='comparison_2x4.pdf',
                        help='Output figure path')
    parser.add_argument('--Q0', type=float, default=1.0)
    parser.add_argument('--Q1', type=float, default=1.0)
    parser.add_argument('--SN', type=int, default=16)
    parser.add_argument('--NIN', type=int, default=4000)
    parser.add_argument('--HID', type=int, default=256)
    parser.add_argument('--BSR', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--delta', type=float, default=0.05)
    args = parser.parse_args()

    # 加载参考数据（如果有）
    ref_data = None
    if args.ref_path and os.path.exists(args.ref_path):
        ref_data = dict(np.load(args.ref_path))
        print(f"[INFO] Loaded reference data from {args.ref_path}")
    else:
        print("[WARN] No reference data provided or file not found. "
              "Spatial relative error plot will use history RRMSE instead.")

    # 为每种模式加载多 seed 数据
    mode_data = {}      # label -> list of npz dicts (rls.npz)
    mode_ang_data = {}  # label -> list of npz dicts (rls_angular.npz)

    for mode, vacuum_mode, label, color, ls, lw,_ in MODE_CONFIG:
        tag_base = build_tag(
            Q0=args.Q0, Q1=args.Q1, mode=mode, vacuum_mode=vacuum_mode,
            SN=args.SN, NIN=args.NIN, HID=args.HID, BSR=args.BSR,
            lr=args.lr, delta=args.delta, seed=None
        )
        tag_base = tag_base.replace('_SEEDNone', '')

        data_list = load_multi_seed(tag_base, SEEDS, args.base_dir, 'rls.npz')
        ang_list = load_multi_seed(tag_base, SEEDS, args.base_dir, 'rls_angular.npz')

        mode_data[label] = data_list
        mode_ang_data[label] = ang_list

        n_ok = len(data_list)
        print(f"[{label}] Loaded {n_ok}/{len(SEEDS)} seeds from tag_base: {tag_base}")

    # ========== 创建 2×4 子组图 ==========
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))

    # ---------- Row 0, Col 0: Total Loss ----------
    ax = axes[0, 0]
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        data_list = mode_data[label]
        epochs, mean, std = compute_mean_std_curves(data_list, 'loss')
        if epochs is not None:
            ax.semilogy(epochs, mean, color=color, linestyle=ls, linewidth=lw,
                        label=lbss, alpha=0.9)
            ax.fill_between(epochs, np.maximum(mean - std, 1e-12), mean + std,
                            color=color, alpha=0.15)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss')
    ax.set_title('(a)')
    ax.legend(loc='upper right', frameon=True, fontsize=7)
    ax.grid(True, which='both', ls='--', alpha=0.4)
    ax.set_ylim(bottom=1e-8)

    # ---------- Row 0, Col 1: Vacuum Violation (入射角通量符合性) ----------
    ax = axes[0, 1]
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        data_list = mode_data[label]
        epochs, mean, std = compute_mean_std_curves(data_list, 'vac_violation_mean')
        if epochs is not None:
            ax.semilogy(epochs, mean, color=color, linestyle=ls, linewidth=lw,
                        label=lbss, alpha=0.9)
            ax.fill_between(epochs, np.maximum(mean - std, 1e-16), mean + std,
                            color=color, alpha=0.15)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Vacuum Violation (mean)')
    ax.set_title('(b)')
    ax.legend(loc='upper right', frameon=True, fontsize=7)
    ax.grid(True, which='both', ls='--', alpha=0.4)
    ax.axhline(y=1e-6, color='k', linestyle='--', linewidth=0.8, alpha=0.5)

    # ---------- Row 0, Col 2: Reflective Violation ----------
    ax = axes[0, 2]
    for mode, vacuum_mode, label, color, ls, lw, lbss in MODE_CONFIG:
        data_list = mode_data[label]
        epochs, mean, std = compute_mean_std_curves(data_list, 'ref_violation_mean')
        if epochs is not None:
            ax.semilogy(epochs, mean, color=color, linestyle=ls, linewidth=lw,
                        label=lbss, alpha=0.9)
            ax.fill_between(epochs, np.maximum(mean - std, 1e-16), mean + std,
                            color=color, alpha=0.15)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Reflective Violation (mean)')
    ax.set_title('(c) ')
    ax.legend(loc='upper right', frameon=True, fontsize=7)
    ax.grid(True, which='both', ls='--', alpha=0.4)
    ax.axhline(y=1e-6, color='k', linestyle='--', linewidth=0.8, alpha=0.5)

    # ---------- Row 0, Col 3: Scalar Flux Distribution ----------
    ax = axes[0, 3]
    for mode, vacuum_mode, label, color, ls, lw,lbss in MODE_CONFIG:
        data_list = mode_data[label]
        coord, mean, std = compute_mean_std_final_flux(data_list)
        if coord is not None:
            ax.plot(coord, mean, color=color, linestyle=ls, linewidth=lw,
                    label=lbss, alpha=0.9)
            ax.fill_between(coord, mean - std, mean + std, color=color, alpha=0.12)

    # 参考解
    if ref_data is not None and 'x' in ref_data and 'scalar_flux' in ref_data:
        ax.plot(ref_data['x'], ref_data['scalar_flux'], 'k-', linewidth=2.5,
                label='Ref.', zorder=10)

    ax.set_xlabel('x')
    ax.set_ylabel(r'$\phi(x)$')
    ax.set_title('(d) ')
    ax.legend(loc='best', frameon=True, fontsize=7)
    ax.grid(True, ls='--', alpha=0.4)

    # ---------- Row 1, Col 0: Relative Error Distribution ----------
    ax = axes[1, 0]
    if ref_data is not None and 'x' in ref_data and 'scalar_flux' in ref_data:
        x_ref = ref_data['x']
        phi_ref = ref_data['scalar_flux']
        for mode, vacuum_mode, label, color, ls, lw,lbss in MODE_CONFIG:
            data_list = mode_data[label]
            fluxes = [d['flux_x'] for d in data_list if 'flux_x' in d]
            coords = [d['flux_x_coord'] for d in data_list if 'flux_x_coord' in d]
            if not fluxes:
                continue
            arr = np.array(fluxes)
            mean_flux = np.mean(arr, axis=0)
            std_flux = np.std(arr, axis=0)
            coord = coords[0] if coords else np.linspace(0, 1, len(mean_flux))

            phi_ref_interp = np.interp(coord, x_ref, phi_ref)
            rel_err = np.abs(mean_flux - phi_ref_interp) / (np.abs(phi_ref_interp) + 1e-12)

            upper_flux = mean_flux + std_flux
            lower_flux = mean_flux - std_flux
            rel_err_upper = np.abs(upper_flux - phi_ref_interp) / (np.abs(phi_ref_interp) + 1e-12)
            rel_err_lower = np.abs(lower_flux - phi_ref_interp) / (np.abs(phi_ref_interp) + 1e-12)

            ax.semilogy(coord, rel_err, color=color, linestyle=ls, linewidth=lw,
                        label=lbss, alpha=0.9)
            ax.fill_between(coord, np.maximum(rel_err_lower, 1e-6), rel_err_upper,
                            color=color, alpha=0.12)
        ax.set_xlabel('x')
        ax.set_ylabel(r'$|\phi_{PINN} - \phi_{ref}| / |\phi_{ref}|$')
        ax.set_title('(e)')
        ax.legend(loc='upper right', frameon=True, fontsize=7)
        ax.grid(True, which='both', ls='--', alpha=0.4)
    else:
        # 没有参考数据，画 history 中的 flux_rel_rmse
        for mode, vacuum_mode, label, color, ls, lw,lbss in MODE_CONFIG:
            data_list = mode_data[label]
            epochs, mean, std = compute_mean_std_curves(data_list, 'flux_rel_rmse')
            if epochs is not None:
                ax.semilogy(epochs, mean, color=color, linestyle=ls, linewidth=lw,
                            label=lbss, alpha=0.9)
                ax.fill_between(epochs, np.maximum(mean - std, 1e-12), mean + std,
                                color=color, alpha=0.15)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(r'$|\phi_{PINN} - \phi_{ref}| / |\phi_{ref}|$')
        ax.set_title('(e) )')
        ax.legend(loc='upper right', frameon=True, fontsize=7)
        ax.grid(True, which='both', ls='--', alpha=0.4)

    # ---------- Row 1, Col 1: PDE Residual Profile ----------
    ax = axes[1, 1]
    for mode, vacuum_mode, label, color, ls, lw,lbss in MODE_CONFIG:
        data_list = mode_data[label]
        coord, mean, std = compute_mean_std_residual(data_list)
        if coord is not None:
            ax.semilogy(coord, mean, color=color, linestyle=ls, linewidth=lw,
                        label=lbss, alpha=0.9)
            ax.fill_between(coord, np.maximum(mean - std, 1e-12), mean + std,
                            color=color, alpha=0.12)
    ax.set_xlabel('x')
    ax.set_ylabel('Mean |PDE Residual|')
    ax.set_title('(f)')
    ax.legend(loc='upper right', frameon=True, fontsize=7)
    ax.grid(True, which='both', ls='--', alpha=0.4)

    # ---------- Row 1, Col 2: RRMSE Bar Chart (mask vs buffer) ----------
    ax = axes[1, 2]
    mask_label = 'all_hard_mask'
    buffer_label = 'all_hard_buffer'

    mask_mean, mask_std = compute_mean_std_scalar(mode_data[mask_label], 'flux_rel_rmse')
    buf_mean, buf_std = compute_mean_std_scalar(mode_data[buffer_label], 'flux_rel_rmse')

    categories = ['all_hard\nmask', 'all_hard\nbuffer']
    means = [m if m is not None else 0 for m in [mask_mean, buf_mean]]
    stds = [s if s is not None else 0 for s in [mask_std, buf_std]]
    bar_colors = [MODE_CONFIG[0][3], MODE_CONFIG[1][3]]  # 蓝、橙
    hatches = ['', '///']  # 填充图案区分，兼容灰度打印

    bars = ax.bar(categories, np.array(means) * 100, yerr=np.array(stds) * 100,
                  color=bar_colors, edgecolor='black', capsize=5, alpha=0.85,
                  error_kw={'linewidth': 1.5})
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)

    ax.set_ylabel('Relative RMSE (%)')
    ax.set_title('(g) ')
    ax.grid(True, axis='y', ls='--', alpha=0.4)



    # ---------- Row 1, Col 3: Angular Flux at Vacuum BC (x=1, mu<0) ----------
    ax = axes[1, 3]
    for mode, vacuum_mode, label, color, ls, lw,lbss in MODE_CONFIG:
        ang_list = mode_ang_data[label]
        if not ang_list:
            continue
        psi_all = []
        mu_common = None
        for d in ang_list:
            if 'x1_mu' in d and 'x1_psi' in d:
                mu = d['x1_mu']
                psi = d['x1_psi']
                if mu_common is None:
                    mu_common = mu
                psi_all.append(psi)
        if psi_all and mu_common is not None:
            arr = np.array(psi_all)
            mean_psi = np.mean(arr, axis=0)
            std_psi = np.std(arr, axis=0)
            mask = mu_common < 0  # 入射方向
            ax.plot(mu_common[mask], mean_psi[mask], color=color, linestyle=ls,
                    linewidth=lw, label=lbss, alpha=0.9)
            ax.fill_between(mu_common[mask],
                            np.maximum(mean_psi[mask] - std_psi[mask], 0),
                            mean_psi[mask] + std_psi[mask],
                            color=color, alpha=0.12)

    ax.axhline(y=0, color='k', linestyle='--', linewidth=1.0)
    ax.set_xlabel(r'$\mu$ (cos$\theta$)')
    ax.set_ylabel(r'Angular Flux $\psi(x=1, \mu)$')
    ax.set_title('(h)')
    ax.legend(loc='upper left', frameon=True, fontsize=7)
    ax.grid(True, ls='--', alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # 根据输出后缀自动选择格式

    plt.savefig("comparison_2x4.pdf", format='pdf', bbox_inches='tight')

    print(f"\n[SAVED] Figure -> {args.output}")
    # plt.show()


if __name__ == '__main__':
    main()
