#!/usr/bin/env python3
"""
plot_case3_paper_total.py — CASE3 学术论文级对比图：硬约束 vs 软约束
PDF 学术发表优化版：统一顶部图例，刻度朝内，内部左上角序号，虚线网格
参考解: SN32 有限差分基准 (sn32_case4_3region.npz, 由 sn32_eigenvalue_CASE3.py 生成, k_eff=1.081754)

适配说明：
- 兼容 net1d_node.py (train_node.py使用) 和 net1d_4region.py (原版)
- 支持 train_node.py 输出的 checkpoint 和 history 文件命名格式
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import glob
import argparse
import traceback
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from numpy.polynomial.legendre import leggauss

# ── 全局学术风格配置 ──
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.5,
    'mathtext.fontset': 'stix',
    # 刻度朝内，四周均显示
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    # 网格虚线
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

# ── 颜色方案 ──
C_HARD = '#2166AC'      # 深蓝 — 硬约束
C_SOFT = '#B2182B'      # 深红 — 软约束
C_REF = '#000000'       # 黑色 — 参考解
C_HARD_FILL = '#2166AC'
C_SOFT_FILL = '#B2182B'
C_HARD_LIGHT = '#92C5DE'
C_SOFT_LIGHT = '#F4A582'

# ── 0. 导入网络 ──
try:
    # ★ 修改：优先尝试 net1d_node.py (train_node.py 使用)
    try:
        from net1d_node import HardInterfaceNet1D, SoftInterfaceNet1D
        _HAS_NET = True
        _NET_MODULE = 'net1d_node'
        print("[INFO] Loaded network from: net1d_node.py")
    except ImportError:
        # 回退到原版
        from net1d_4region import HardInterfaceNet1D, SoftInterfaceNet1D
        _HAS_NET = True
        _NET_MODULE = 'net1d_4region'
        print("[INFO] Loaded network from: net1d_4region.py")
except ImportError:
    _HAS_NET = False
    _NET_MODULE = None
    print("[ERROR] Neither net1d_node.py nor net1d_4region.py found!")


# ════════════════════════════════════════════════════════════════════
# 1. 辅助函数
# ════════════════════════════════════════════════════════════════════

def leggauss_torch(order, dev):
    mu, w = leggauss(order)
    return (torch.tensor(mu, dtype=torch.float32, device=dev),
            torch.tensor(w, dtype=torch.float32, device=dev))


def load_reference(ref_path):
    if not os.path.exists(ref_path):
        return None
    return dict(np.load(ref_path))


def rebuild_model_from_ckpt(ckpt, device):
    """从 checkpoint 重建模型 - 适配 train_node.py 的保存格式"""
    if not isinstance(ckpt, dict):
        raise TypeError(f"Checkpoint is not a dict, got {type(ckpt)}.")

    args = ckpt.get('args') or {}
    if not isinstance(args, dict):
        args = {}

    state_dict = ckpt.get('model_state_dict')
    if state_dict is None:
        state_dict = ckpt.get('state_dict') or ckpt.get('model')
    if state_dict is None:
        raise ValueError(f"Checkpoint missing 'model_state_dict'.")

    bc_mode = args.get('bc_mode', 'all_hard_buffer')
    n_regions = ckpt.get('n_regions', len(args.get('interfaces', [])) + 1)

    # 提取 mu_phi 和 w_phi
    mu_phi = state_dict.get('mu_phi', None)
    w_phi = state_dict.get('w_phi', None)
    mu_phi_np = mu_phi.cpu().numpy() if mu_phi is not None else np.array([])
    w_phi_np = w_phi.cpu().numpy() if w_phi is not None else np.array([])

    if not _HAS_NET:
        raise RuntimeError("Network classes not available.")

    # 根据约束模式创建模型
    if bc_mode == 'all_hard_buffer':
        model = HardInterfaceNet1D(
            x_end=args.get('x_end', 1.0),
            interfaces=args.get('interfaces', []),
            bc_left=args.get('bc_left', 'R'),
            bc_right=args.get('bc_right', 'V'),
            sigma_t=args.get('sigma_t', [1.0]),
            sigma_s=args.get('sigma_s', [0.7]),
            nu_sigma_f=args.get('nu_sigma_f', [0.8]),
            mu_phi=mu_phi_np,
            w_phi=w_phi_np,
            bc_mode='all_hard_buffer',
            delta=args.get('delta', 0.05),
            fourier_dim=args.get('fourier_dim', 64),
            n_hidden=args.get('n_hidden', 256),
            n_layers=args.get('n_layers', 5),
            sigma=args.get('sigma', 1.0),
            use_checkpoint=args.get('use_checkpoint', False),
        ).to(device)
    else:
        model = SoftInterfaceNet1D(
            x_end=args.get('x_end', 1.0),
            interfaces=args.get('interfaces', []),
            n_regions=n_regions,
            fourier_dim=args.get('fourier_dim', 64),
            n_hidden=args.get('n_hidden', 256),
            n_layers=args.get('n_layers', 5),
            sigma=args.get('sigma', 1.0),
            use_checkpoint=args.get('use_checkpoint', False),
        ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    keff_pred = None
    if 'k_eff' in ckpt:
        k = ckpt['k_eff']
        keff_pred = float(k) if not isinstance(k, np.ndarray) else float(k.item())

    return model, args, keff_pred


def evaluate_scalar_flux(model, x, quad_order_eval, device):
    mu_eval, w_eval = leggauss_torch(quad_order_eval, device)
    n_eval = len(mu_eval)
    N_pts = x.shape[0]
    with torch.no_grad():
        psi_rep = model(x.repeat_interleave(n_eval), mu_eval.repeat(N_pts))
        psi_mat = psi_rep.reshape(N_pts, n_eval)
        phi = torch.sum(psi_mat * w_eval.unsqueeze(0), dim=1)
    return phi


def normalize_flux(phi):
    phi = np.asarray(phi, dtype=np.float64)
    return phi / (np.mean(phi) + 1e-12)


# ════════════════════════════════════════════════════════════════════
# 通用函数：子图内部左上角标注序号
# ════════════════════════════════════════════════════════════════════

def add_panel_label(ax, label, x=-0.23, y=1.05):
    """在 axes 内部左上角放置 标签，带半透明白底防遮挡"""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=15, fontweight='bold',
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='square,pad=0.2', facecolor='white',
                     edgecolor='none', alpha=0.7))


# ════════════════════════════════════════════════════════════════════
# 2. 加载单个案例
# ════════════════════════════════════════════════════════════════════

def load_single_case(case_dir, ref_data, device):
    """加载单个训练案例 - 适配 train_node.py 的输出格式"""

    # ★ 适配 train_node.py 的 checkpoint 文件命名
    ckpt_patterns = [
        "*_final_ckpt.pt",      # train_node.py 默认格式: case9_{mode}_keffiterative_seed{N}_final_ckpt.pt
        "checkpoint_final.pt",
        "best_ckpt.pt",
        "checkpoint_*.pt"
    ]

    ckpt_paths = []
    for pattern in ckpt_patterns:
        ckpt_paths = glob.glob(os.path.join(case_dir, pattern))
        if ckpt_paths:
            break

    if not ckpt_paths:
        raise FileNotFoundError(f"No checkpoint in {case_dir}")
    ckpt_path = ckpt_paths[0]

    # ★ 适配 train_node.py 的 history 文件命名
    hist_patterns = [
        "*_history.npz",        # train_node.py 默认格式: case9_{mode}_keffiterative_seed{N}_history.npz
        "history.npz",
        "training_history.npz"
    ]

    hist = None
    for pattern in hist_patterns:
        hist_paths = glob.glob(os.path.join(case_dir, pattern))
        if hist_paths:
            hist = dict(np.load(hist_paths[0]))
            break

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, args, keff_pred = rebuild_model_from_ckpt(ckpt, device)

    # 硬约束模式：迭代更新界面数据
    if args.get('bc_mode') == 'all_hard_buffer' and hasattr(model, 'update_interface_data'):
        keff_val = keff_pred if keff_pred is not None else 1.0
        state_dict = ckpt.get('model_state_dict', {})

        mu_phi_tensor = state_dict.get('mu_phi', None)
        if mu_phi_tensor is not None and len(mu_phi_tensor) > 0:
            mu_t = mu_phi_tensor.to(device)
        else:
            # ★ 修改：默认值从 32 改为 16，与 train_node.py 一致
            qorder = args.get('quad_order_phi', 16)
            mu_std, _ = leggauss(qorder)
            mu_t = torch.tensor(mu_std, dtype=torch.float32, device=device)

        x_end = args.get('x_end', 1.0)
        x_eval = torch.tensor(np.linspace(0, x_end, 400), dtype=torch.float32, device=device)

        def _phi_old_const(x_val):
            return 1.0

        model.update_interface_data(mu_angles=mu_t, keff=keff_val, phi_old_interp=_phi_old_const)

        # 迭代更新 phi_old
        for iteration in range(3):
            with torch.no_grad():
                phi_pinn = evaluate_scalar_flux(
                    model, x_eval, args.get('quad_order_eval', 16), device
                ).cpu().numpy()

            phi_pinn_nonneg = np.maximum(phi_pinn, 0.0)
            phi_mean = phi_pinn_nonneg.mean()
            phi_old_norm = phi_pinn_nonneg / phi_mean if phi_mean > 1e-12 else np.ones_like(phi_pinn_nonneg)

            x_cpu = x_eval.cpu().numpy()
            def phi_old_scalar(x_val, _x=x_cpu, _p=phi_old_norm):
                idx = max(0, min(len(_x) - 2, np.searchsorted(_x, float(x_val)) - 1))
                t = (float(x_val) - _x[idx]) / (_x[idx + 1] - _x[idx] + 1e-12)
                return float(_p[idx] * (1.0 - t) + _p[idx + 1] * t)

            model.update_interface_data(mu_angles=mu_t, keff=keff_val, phi_old_interp=phi_old_scalar)

    n_regions = ckpt.get('n_regions', len(args.get('interfaces', [])) + 1)
    x_ref = torch.tensor(ref_data['x'], dtype=torch.float32, device=device)

    # ★ 修改：默认求积阶数为 16
    phi_pinn = evaluate_scalar_flux(
        model, x_ref, args.get('quad_order_eval', 16), device
    ).cpu().numpy()

    phi_ref = ref_data['scalar_flux'].astype(np.float64)
    phi_pinn_norm = normalize_flux(phi_pinn)
    phi_ref_norm = normalize_flux(phi_ref)

    rmse = np.sqrt(np.mean((phi_pinn_norm - phi_ref_norm) ** 2))
    rel_rmse = np.mean(np.abs(phi_pinn_norm - phi_ref_norm) / (np.abs(phi_ref_norm) + 1e-12))
    max_err = np.max(np.abs(phi_pinn_norm - phi_ref_norm))

    keff_ref = float(ref_data['keff'])
    keff_err = abs(keff_pred - keff_ref) / keff_ref if keff_ref else None

    dir_name = os.path.basename(os.path.normpath(case_dir))
    seed = None
    for part in dir_name.split('_'):
        if part.startswith('seed'):
            try:
                seed = int(part[4:])
            except ValueError:
                pass

    return {
        'label': dir_name,
        'seed': seed,
        'n_regions': n_regions,
        'bc_mode': args.get('bc_mode', 'unknown'),
        'interfaces': args.get('interfaces', []),
        'x': ref_data['x'],
        'phi_pinn': phi_pinn_norm,
        'phi_ref': phi_ref_norm,
        'rmse': rmse,
        'rel_rmse': rel_rmse,
        'max_err': max_err,
        'keff_pred': keff_pred,
        'keff_ref': keff_ref,
        'keff_err': keff_err,
        'history': hist,
    }


# ════════════════════════════════════════════════════════════════════
# 3. 统计聚合
# ════════════════════════════════════════════════════════════════════

def aggregate_cases(cases):
    x = cases[0]['x']
    phi_all = np.stack([c['phi_pinn'] for c in cases], axis=0)
    phi_mean = phi_all.mean(axis=0)
    phi_std = phi_all.std(axis=0)
    phi_median = np.median(phi_all, axis=0)
    phi_p5 = np.percentile(phi_all, 5, axis=0)
    phi_p95 = np.percentile(phi_all, 95, axis=0)

    err_all = np.abs(phi_all - cases[0]['phi_ref'][np.newaxis, :])
    err_mean = err_all.mean(axis=0)
    err_std = err_all.std(axis=0)

    keff_preds = np.array([c['keff_pred'] for c in cases])
    keff_errs = np.array([c['keff_err'] for c in cases])
    rmses = np.array([c['rmse'] for c in cases])
    rel_rmses = np.array([c['rel_rmse'] for c in cases])
    max_errs = np.array([c['max_err'] for c in cases])

    return {
        'x': x,
        'phi_all': phi_all,
        'phi_mean': phi_mean,
        'phi_std': phi_std,
        'phi_median': phi_median,
        'phi_p5': phi_p5,
        'phi_p95': phi_p95,
        'err_all': err_all,
        'err_mean': err_mean,
        'err_std': err_std,
        'keff_preds': keff_preds,
        'keff_errs': keff_errs,
        'rmses': rmses,
        'rel_rmses': rel_rmses,
        'max_errs': max_errs,
        'keff_ref': cases[0]['keff_ref'],
        'phi_ref': cases[0]['phi_ref'],
        'interfaces': cases[0]['interfaces'],
        'n_regions': cases[0]['n_regions'],
    }


def aggregate_history(cases, metric_key):
    """聚合历史数据 - 适配 train_node.py 的 history 格式"""
    all_curves = []
    common_epochs = None

    for c in cases:
        if c['history'] is None or metric_key not in c['history']:
            return None

        ep = np.array(c['history']['epoch'])
        val = np.array(c['history'][metric_key])

        if common_epochs is None:
            common_epochs = ep
        elif len(ep) != len(common_epochs):
            min_len = min(len(ep), len(common_epochs))
            common_epochs = common_epochs[:min_len]
            ep = ep[:min_len]
            val = val[:min_len]

        all_curves.append(val)

    all_arr = np.stack(all_curves, axis=0)

    return {
        'epochs': common_epochs,
        'mean': all_arr.mean(axis=0),
        'std': all_arr.std(axis=0),
        'all': all_arr,
        'median': np.median(all_arr, axis=0),
        'p5': np.percentile(all_arr, 5, axis=0),
        'p95': np.percentile(all_arr, 95, axis=0),
    }


# ════════════════════════════════════════════════════════════════════
# 4. 绘图函数 (无单独图例，收集 handle 供统一图例使用)
# ════════════════════════════════════════════════════════════════════

def _mark_interfaces(ax, interfaces, ylim=None):
    for xi in interfaces:
        ax.axvline(xi, color='gray', linestyle='--', alpha=0.4, linewidth=0.7)


# ── 子图 1: Scalar Flux Mean±Std ──
def plot_flux_comparison(ax, hard_agg, soft_agg, legend_handles, legend_labels):
    x = hard_agg['x']

    line_ref, = ax.plot(x, hard_agg['phi_ref'], color=C_REF, linestyle='-.',
                        linewidth=2.5, label='Reference (SN32)', zorder=10)

    ax.fill_between(x, hard_agg['phi_mean'] - hard_agg['phi_std'],
                    hard_agg['phi_mean'] + hard_agg['phi_std'],
                    color=C_HARD_FILL, alpha=0.20)
    line_hard, = ax.plot(x, hard_agg['phi_mean'], color=C_HARD, linewidth=1.8,
                         label='Hard (mean)', zorder=8)
    if not any('Hard (mean)' in l for l in legend_labels):
        legend_handles.append(line_hard)
        legend_labels.append('Hard (mean)')

    ax.fill_between(x, soft_agg['phi_mean'] - soft_agg['phi_std'],
                    soft_agg['phi_mean'] + soft_agg['phi_std'],
                    color=C_SOFT_FILL, alpha=0.20)
    line_soft, = ax.plot(x, soft_agg['phi_mean'], color=C_SOFT, linewidth=1.8,
                         linestyle='--', label='Soft (mean)', zorder=7)
    if not any('Soft (mean)' in l for l in legend_labels):
        legend_handles.append(line_soft)
        legend_labels.append('Soft (mean)')

    if not any('Reference' in l for l in legend_labels):
        legend_handles.append(line_ref)
        legend_labels.append('Reference (SN32)')

    _mark_interfaces(ax, hard_agg['interfaces'])
    ax.set_ylabel(r' $\phi(x)$')
    ax.set_xlabel(r' $x$ (cm)')
    ax.set_xlim(0, 1)
    ax.axvline(0.5, color='gray', linestyle='--', alpha=0.4, linewidth=1.2)
    ax.axvline(0.6, color='gray', linestyle='--', alpha=0.4, linewidth=1.2)
    add_panel_label(ax, '(a)')


# ── 子图 2: Absolute Error Mean±Std ──
def plot_error_comparison(ax, hard_agg, soft_agg):
    x = hard_agg['x']

    ax.fill_between(x, hard_agg['err_mean'] - hard_agg['err_std'],
                    hard_agg['err_mean'] + hard_agg['err_std'],
                    color=C_HARD_FILL, alpha=0.25)
    ax.plot(x, hard_agg['err_mean'], color=C_HARD, linewidth=1.8)

    ax.fill_between(x, soft_agg['err_mean'] - soft_agg['err_std'],
                    soft_agg['err_mean'] + soft_agg['err_std'],
                    color=C_SOFT_FILL, alpha=0.25)
    ax.plot(x, soft_agg['err_mean'], color=C_SOFT, linewidth=1.8, linestyle='--')

    _mark_interfaces(ax, hard_agg['interfaces'])
    ax.set_xlabel(r'$x$ (cm)')
    ax.set_ylabel(r'$|\phi_{\mathrm{PINN}} - \phi_{\mathrm{Ref}}|$')
    ax.set_xlim(0, 1)
    ax.axvline(0.5, color='gray', linestyle='--', alpha=0.4, linewidth=1.2)
    ax.axvline(0.6, color='gray', linestyle='--', alpha=0.4, linewidth=1.2)
    add_panel_label(ax, '(b)')


# ── 子图 3: k_eff Convergence ──
def plot_keff_convergence(ax, hard_cases, soft_cases, keff_ref, legend_handles, legend_labels):
    for label, cases, color, fill_color in [
        ('Hard', hard_cases, C_HARD, C_HARD_LIGHT),
        ('Soft', soft_cases, C_SOFT, C_SOFT_LIGHT),
    ]:
        agg = aggregate_history(cases, 'k_eff')
        if agg is None:
            continue

        ax.fill_between(agg['epochs'], agg['p5'], agg['p95'],
                        color=fill_color, alpha=0.4)
        line, = ax.plot(agg['epochs'], agg['mean'], color=color, linewidth=2,
                        label=f'{label} (mean)')
        if not any(f'{label} (mean)' in l for l in legend_labels):
            legend_handles.append(line)
            legend_labels.append(f'{label} (mean)')

        for i in range(agg['all'].shape[0]):
            ax.plot(agg['epochs'], agg['all'][i], color=color, alpha=0.15, linewidth=0.5)

    ref_line = ax.axhline(keff_ref, color=C_REF, linewidth=2, linestyle='-.')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'$k_{\mathrm{eff}}$')
    add_panel_label(ax, '(c)')
    ax.set_xticks([0, 20000, 40000])
    ax.set_ylim(1.0, 1.083)


# ── 子图 4: PDE Loss Convergence ──
def plot_loss_convergence(ax, hard_cases, soft_cases):
    for label, cases, color, fill_color in [
        ('Hard', hard_cases, C_HARD, C_HARD_LIGHT),
        ('Soft', soft_cases, C_SOFT, C_SOFT_LIGHT),
    ]:
        agg = aggregate_history(cases, 'loss_pde')
        if agg is None:
            continue

        ax.fill_between(agg['epochs'], agg['p5'], agg['p95'],
                        color=fill_color, alpha=0.4)
        ax.plot(agg['epochs'], agg['mean'], color=color, linewidth=2)

        for i in range(agg['all'].shape[0]):
            ax.plot(agg['epochs'], agg['all'][i], color=color, alpha=0.12, linewidth=0.5)

    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('PDE Residual Loss')
    ax.set_xticks([0, 20000, 40000])
    add_panel_label(ax, '(d)')


# ── 子图 5: Flux RMSE Convergence ──
def plot_rmse_convergence(ax, hard_cases, soft_cases):
    for label, cases, color, fill_color in [
        ('Hard', hard_cases, C_HARD, C_HARD_LIGHT),
        ('Soft', soft_cases, C_SOFT, C_SOFT_LIGHT),
    ]:
        agg = aggregate_history(cases, 'flux_rmse')
        if agg is None:
            continue

        ax.fill_between(agg['epochs'], agg['p5'], agg['p95'],
                        color=fill_color, alpha=0.4)
        ax.plot(agg['epochs'], agg['mean'], color=color, linewidth=2)

        for i in range(agg['all'].shape[0]):
            ax.plot(agg['epochs'], agg['all'][i], color=color, alpha=0.12, linewidth=0.5)

    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Flux RMSE')
    add_panel_label(ax, '(e)')
    ax.set_xticks([0, 20000, 40000])


# ── 子图 6: k_eff Distribution (Box + Scatter) ──
def plot_keff_distribution(ax, hard_agg, soft_agg):
    data = [hard_agg['keff_preds'], soft_agg['keff_preds']]
    labels_box = ['Hard', 'Soft']
    colors_box = [C_HARD_LIGHT, C_SOFT_LIGHT]
    colors_edge = [C_HARD, C_SOFT]

    bp = ax.boxplot(data, labels=labels_box, patch_artist=True, widths=0.5,
                    showmeans=True, meanprops=dict(marker='D', markerfacecolor='white',
                                                    markeredgecolor='black', markersize=6))

    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    for median, color in zip(bp['medians'], colors_edge):
        median.set_color(color)
        median.set_linewidth(2)

    ax.axhline(hard_agg['keff_ref'], color=C_REF, linewidth=1.5, linestyle='-.',
               label='SN32 Reference')
    ax.set_ylabel(r'$k_{\mathrm{eff}}$')
    ax.set_ylim(1.0815, 1.0822)     # SN32 k_ref=1.081754, 下限微调以包含参考线
    add_panel_label(ax, '(f)')


# ── 子图 7: Error Statistics Summary ──
def plot_error_statistics(ax, hard_agg, soft_agg):
    metrics = ['RMSE', 'Rel-RMSE', 'Max Error']

    hard_vals = [hard_agg['rmses'].mean(), hard_agg['rel_rmses'].mean(), hard_agg['max_errs'].mean()]
    hard_stds = [hard_agg['rmses'].std(), hard_agg['rel_rmses'].std(), hard_agg['max_errs'].std()]

    soft_vals = [soft_agg['rmses'].mean(), soft_agg['rel_rmses'].mean(), soft_agg['max_errs'].mean()]
    soft_stds = [soft_agg['rmses'].std(), soft_agg['rel_rmses'].std(), soft_agg['max_errs'].std()]

    x_pos = np.arange(len(metrics))
    width = 0.35

    ax.bar(x_pos - width/2, hard_vals, width, yerr=hard_stds, color=C_HARD, alpha=0.8,
           label='Hard', capsize=4, edgecolor='black', linewidth=0.5)
    ax.bar(x_pos + width/2, soft_vals, width, yerr=soft_stds, color=C_SOFT, alpha=0.8,
           label='Soft', capsize=4, edgecolor='black', linewidth=0.5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(metrics)
    ax.set_ylabel('Flux Error')
    ax.set_yscale('log')
    add_panel_label(ax, '(g)')


# ════════════════════════════════════════════════════════════════════
# 5. 主函数
# ════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='CASE3 Paper: Hard vs Soft Constraint Comparison (适配 train_node.py, SN32基准)')
    parser.add_argument('--hard_dirs', type=str, nargs='+', required=True,
                        help='Hard constraint case directories')
    parser.add_argument('--soft_dirs', type=str, nargs='+', required=True,
                        help='Soft constraint case directories')
    parser.add_argument('--ref_3region', type=str, default='sn32_case3_3region.npz',
                        help='Reference data for 3-region case (SN32)')
    parser.add_argument('--ref_2region', type=str, default='sn32_case4_2region.npz',
                        help='Reference data for 2-region case (fallback, SN32)')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--out_dir', type=str, default='paper_figures')

    args = parser.parse_args()

    device = torch.device(
        f'cuda:{args.gpu}' if args.gpu >= 0 and torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Using network module: {_NET_MODULE}")

    ref_3 = load_reference(args.ref_3region)
    ref_2 = load_reference(args.ref_2region)
    ref_data = ref_3 if ref_3 else ref_2

    if ref_data is None:
        print("[ERROR] No reference data found!")
        return

    print(f"[INFO] Reference keff={ref_data['keff']:.5f}")
    keff_ref = float(ref_data['keff'])

    def load_group(dirs, name):
        cases = []
        for d in dirs:
            d = d.strip().strip('"').strip("'")
            if not d or not os.path.exists(d):
                print(f" [WARN] Not found: {d}")
                continue
            try:
                c = load_single_case(d, ref_data, device)
                cases.append(c)
                print(f" [OK] {name}: {c['label']} | seed={c['seed']} | "
                      f"RMSE={c['rmse']:.3e} | keff_err={c['keff_err']*100:.3f}%")
            except Exception as e:
                print(f" [SKIP] {d}: {e}")
                traceback.print_exc()
        return cases

    print("\n=== Loading Hard Constraint Cases ===")
    hard_cases = load_group(args.hard_dirs, 'Hard')
    print("\n=== Loading Soft Constraint Cases ===")
    soft_cases = load_group(args.soft_dirs, 'Soft')

    if not hard_cases or not soft_cases:
        print("[ERROR] Need at least one case per group!")
        return

    print(f"\n[INFO] Hard: {len(hard_cases)} cases | Soft: {len(soft_cases)} cases")

    hard_agg = aggregate_cases(hard_cases)
    soft_agg = aggregate_cases(soft_cases)

    os.makedirs(args.out_dir, exist_ok=True)

    # 创建 2x4 的组合图 (PDF 学术版)
    fig = plt.figure(figsize=(13, 6))
    gs = GridSpec(2, 4, figure=fig, wspace=0.30, hspace=0.40,
                  top=0.88, bottom=0.10, left=0.06, right=0.97)

    # 收集统一图例的 handles 和 labels
    legend_handles = []
    legend_labels = []

    ax1 = fig.add_subplot(gs[0, 0])
    plot_flux_comparison(ax1, hard_agg, soft_agg, legend_handles, legend_labels)

    ax2 = fig.add_subplot(gs[0, 1])
    plot_error_comparison(ax2, hard_agg, soft_agg)

    ax3 = fig.add_subplot(gs[0, 2])
    plot_keff_convergence(ax3, hard_cases, soft_cases, keff_ref, legend_handles, legend_labels)

    ax4 = fig.add_subplot(gs[0, 3])
    plot_loss_convergence(ax4, hard_cases, soft_cases)

    ax5 = fig.add_subplot(gs[1, 0])
    plot_rmse_convergence(ax5, hard_cases, soft_cases)

    ax6 = fig.add_subplot(gs[1, 1])
    plot_keff_distribution(ax6, hard_agg, soft_agg)

    ax7 = fig.add_subplot(gs[1, 2])
    plot_error_statistics(ax7, hard_agg, soft_agg)

    # 第8个子图位置留空（可后续扩展）
    ax8 = fig.add_subplot(gs[1, 3])
    ax8.axis('off')

    # ============================================================
    # 统一图例置于图片最上部
    # ============================================================
    if legend_handles:
        fig.legend(handles=legend_handles, labels=legend_labels,
                   loc='lower center', bbox_to_anchor=(0.5, 0.915),
                   ncol=len(legend_handles), fontsize=9.5,
                   frameon=True, edgecolor='black', fancybox=False,
                   borderpad=0.6, handlelength=2.5, columnspacing=2.0)

    save_path = os.path.join(args.out_dir, 'combined_figure.pdf')
    plt.savefig(save_path, format='pdf')
    plt.close()
    print(f"\n[OK] Combined figure saved: {save_path}")

    print(f"\n{'='*60}")
    print(f" Combined figure saved to: {save_path}")
    print(f"{'='*60}")

    # ============================================================
    # 新增：输出 keff(pcm), RMSE通量(%), 最大通量误差(%) 汇总
    # ============================================================
    print(f"\n{'='*70}")
    print("SUMMARY: keff误差(pcm) | 通量RMSE(%) | 通量最大误差(%)")
    print(f"{'='*70}")
    print(f"{'Strategy':<15} {'keff误差(pcm)':<18} {'通量RMSE(%)':<16} {'最大通量误差(%)':<18}")
    print(f"{'-'*70}")

    # Hard 约束统计
    keff_err_hard = np.abs(hard_agg['keff_preds'] - hard_agg['keff_ref']) * 1e5
    keff_hard_mean = keff_err_hard.mean()
    keff_hard_std = keff_err_hard.std()
    rmse_hard_mean = hard_agg['rmses'].mean() * 100
    rmse_hard_std = hard_agg['rmses'].std() * 100
    max_err_hard_mean = hard_agg['max_errs'].mean() * 100
    max_err_hard_std = hard_agg['max_errs'].std() * 100

    print(f"{'Hard':<15} {keff_hard_mean:.2f}±{keff_hard_std:.2f}       "
          f"{rmse_hard_mean:.2f}±{rmse_hard_std:.2f}       "
          f"{max_err_hard_mean:.2f}±{max_err_hard_std:.2f}")

    # Soft 约束统计
    keff_err_soft = np.abs(soft_agg['keff_preds'] - soft_agg['keff_ref']) * 1e5
    keff_soft_mean = keff_err_soft.mean()
    keff_soft_std = keff_err_soft.std()
    rmse_soft_mean = soft_agg['rmses'].mean() * 100
    rmse_soft_std = soft_agg['rmses'].std() * 100
    max_err_soft_mean = soft_agg['max_errs'].mean() * 100
    max_err_soft_std = soft_agg['max_errs'].std() * 100

    print(f"{'Soft':<15} {keff_soft_mean:.2f}±{keff_soft_std:.2f}       "
          f"{rmse_soft_mean:.2f}±{rmse_soft_std:.2f}       "
          f"{max_err_soft_mean:.2f}±{max_err_soft_std:.2f}")

    print(f"{'-'*70}")
    print("注: keff误差 = |k_eff - k_ref| × 10⁵ (pcm)")
    print("    通量RMSE   = sqrt(mean((φ_PINN - φ_ref)²)) × 100%")
    print("    最大误差   = max|φ_PINN - φ_ref| × 100%")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
