#!/usr/bin/env python3
"""
plot_case5.py — 1D三区域中子输运反问题结果汇总图 (2×3)
学术发表优化版：统一顶部图例，刻度朝内，内部左上角序号，虚线网格，PDF输出

布局修改：
- (c) 替换为 νΣ_f 推断相对误差柱状图（原图f内容）
- (e) 仅显示 Hard 模式通量误差
- (f) 仅显示 Soft 模式通量误差
- 图(e)(f) 采用独立子图，便于分别观察
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import glob
import argparse
import torch
import torch.nn as nn
import sys

# ==================== 全局学术风格配置 ====================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'STIXGeneral'],
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 8.5,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'lines.linewidth': 1.5,
    'lines.markersize': 4,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

COLORS = {
    'hard': '#D55E00',
    'soft': '#0072B2',
    'true': '#009E73',
    'fuel': '#E69F00',
    'struct': '#CC79A7',
    'reflec': '#56B4E9',
    'gray': '#999999',
}

TRUE_NU_SIGMA_F = 0.80
REGION_NAMES = ['Fuel', 'Structure', 'Reflector']

HARD_FOLDERS = [
    "inverse_all_hard_buffer_nmeas50_uniform_seed10",
    "inverse_all_hard_buffer_nmeas50_uniform_seed20",
    "inverse_all_hard_buffer_nmeas50_uniform_seed30",
    "inverse_all_hard_buffer_nmeas50_uniform_seed50",
]
SOFT_FOLDERS = [
    "inverse_all_soft_nmeas50_uniform_seed10",
    "inverse_all_soft_nmeas50_uniform_seed20",
    "inverse_all_soft_nmeas50_uniform_seed30",
    "inverse_all_soft_nmeas50_uniform_seed40",

]

def add_panel_label(ax, label, x=-0.18, y=1.06):
    ax.text(x, y, label,
            transform=ax.transAxes,
            fontsize=15, fontweight='bold',
            verticalalignment='top',
            horizontalalignment='left',
            bbox=dict(boxstyle='square,pad=0.2',
                      facecolor='white', edgecolor='none', alpha=0.7))

def _extract_model_from_ckpt(ckpt):
    candidate_keys = ['model', 'net', 'network', 'pinn']
    for k in candidate_keys:
        if k in ckpt and isinstance(ckpt[k], nn.Module):
            return ckpt[k]
    return None

def _import_net1d_node():
    try:
        from net1d_node import HardInterfaceNet1D, SoftInterfaceNet1D
        return HardInterfaceNet1D, SoftInterfaceNet1D
    except ImportError:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [script_dir, os.path.join(script_dir, '..'), os.getcwd()]
        for p in candidates:
            if p not in sys.path:
                sys.path.insert(0, p)
            try:
                from net1d_node import HardInterfaceNet1D, SoftInterfaceNet1D
                return HardInterfaceNet1D, SoftInterfaceNet1D
            except ImportError:
                continue
    return None, None

def evaluate_pinn_dense(ckpt_path, x_fine, n_sn=16):
    if not os.path.exists(ckpt_path):
        return None, f"checkpoint文件不存在: {ckpt_path}"

    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = _extract_model_from_ckpt(ckpt)

    if model is None:
        if 'args' not in ckpt:
            return None, "checkpoint缺少'args'字典，无法重建模型架构"

        args = ckpt['args']
        bc_mode = args.get('bc_mode', 'all_hard_buffer')

        quad_order = args.get('quad_order_phi', n_sn)
        from numpy.polynomial.legendre import leggauss
        mu_np, w_np = leggauss(quad_order)
        mu = torch.tensor(mu_np, dtype=torch.float32)
        w = torch.tensor(w_np, dtype=torch.float32)

        HardInterfaceNet1D, SoftInterfaceNet1D = _import_net1d_node()
        if HardInterfaceNet1D is None:
            return None, "无法导入 net1d_node 模块"

        if bc_mode == 'all_hard_buffer':
            model = HardInterfaceNet1D(
                x_end=args['x_end'],
                interfaces=args['interfaces'],
                bc_left=args['bc_left'],
                bc_right=args['bc_right'],
                sigma_t=args['sigma_t'],
                sigma_s=args['sigma_s'],
                nu_sigma_f=args['nu_sigma_f'],
                mu_phi=mu_np,
                w_phi=w_np,
                bc_mode=bc_mode,
                delta=args.get('delta', 0.05),
                fourier_dim=args.get('fourier_dim', 64),
                n_hidden=args.get('n_hidden', 256),
                n_layers=args.get('n_layers', 5),
                use_checkpoint=False
            )
        else:
            n_regions = len(args.get('interfaces', [])) + 1
            model = SoftInterfaceNet1D(
                x_end=args['x_end'],
                interfaces=args['interfaces'],
                n_regions=n_regions,
                fourier_dim=args.get('fourier_dim', 64),
                n_hidden=args.get('n_hidden', 256),
                n_layers=args.get('n_layers', 5),
                use_checkpoint=False
            )

        state_dict = ckpt.get('model_state_dict', ckpt.get('state_dict', None))
        if state_dict is None:
            return None, "checkpoint中未找到model_state_dict"

        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)

    mu = ckpt.get('mu', None)
    w = ckpt.get('w', None)
    if mu is None or w is None:
        from numpy.polynomial.legendre import leggauss
        quad_order = args.get('quad_order_phi', n_sn) if 'args' in ckpt else n_sn
        mu, w = leggauss(quad_order)
        mu = np.array(mu, dtype=np.float32)
        w = np.array(w, dtype=np.float32)

    model.eval()
    device = next(model.parameters()).device
    x_t = torch.tensor(x_fine, dtype=torch.float32, device=device)

    phi_pred = torch.zeros(len(x_fine), device=device)
    with torch.no_grad():
        for m, weight in zip(mu, w):
            mu_vec = torch.full_like(x_t, float(m))
            try:
                try:
                    psi = model(x_t, mu_vec)
                except TypeError:
                    keff = ckpt.get('k_eff', ckpt.get('keff', 1.0))
                    psi = model(x_t, mu_vec, keff=keff)
            except Exception as e:
                return None, f"模型前向传播失败: {e}"
            phi_pred += psi * float(weight)

    return phi_pred.cpu().numpy(), None

def load_from_folder_list(base_dir, folder_list):
    results = {'history': [], 'cs': [], 'flux': [], 'folders': [], 'ckpt_paths': []}
    for folder in folder_list:
        case_dir = os.path.join(base_dir, folder)
        if not os.path.exists(case_dir):
            print(f"  Warning: {case_dir} not found, skipping")
            continue

        hist_files = glob.glob(os.path.join(case_dir, "*history.npz"))
        cs_files = glob.glob(os.path.join(case_dir, "*results.npz"))
        flux_files = glob.glob(os.path.join(case_dir, "*flux_comparison.npz"))
        ckpt_files = glob.glob(os.path.join(case_dir, "*checkpoint.pt"))

        if not hist_files:
            print(f"  Warning: Missing history.npz in {case_dir}")
            continue
        if not cs_files:
            print(f"  Warning: Missing results.npz in {case_dir}")
            continue

        results['history'].append(np.load(hist_files[0]))

        cs_raw = np.load(cs_files[0])
        cs_dict = dict(cs_raw)
        if 'recovered_sigma_f' in cs_dict and 'nu_sigma_f' not in cs_dict:
            cs_dict['nu_sigma_f'] = np.array([float(cs_dict['recovered_sigma_f'])])
        results['cs'].append(cs_dict)

        if flux_files:
            results['flux'].append(np.load(flux_files[0]))
        elif ckpt_files:
            ckpt = torch.load(ckpt_files[0], map_location='cpu')
            x_meas = ckpt.get('x_measured', np.array([]))
            phi_meas = ckpt.get('phi_measured', np.array([]))
            flux_fallback = {
                'x_ref': x_meas,
                'phi_ref': phi_meas,
                'x': x_meas,
                'phi_pred': phi_meas
            }
            results['flux'].append(flux_fallback)
            print(f"  [Fallback] Using checkpoint measurements for flux in {folder}")
        else:
            print(f"  Warning: Missing flux_comparison.npz and checkpoint.pt in {case_dir}")
            continue

        if ckpt_files:
            results['ckpt_paths'].append(ckpt_files[0])
            print(f"  [Found] Checkpoint: {ckpt_files[0]}")
        else:
            results['ckpt_paths'].append(None)

        results['folders'].append(folder)
    print(f"  Successfully loaded {len(results['history'])} / {len(folder_list)} runs")
    return results

def aggregate_history(results, key):
    epochs = results['history'][0]['epoch']
    data = np.array([h[key] for h in results['history']])
    return epochs, np.mean(data, axis=0), np.std(data, axis=0)

def plot_summary_figure(hard_results, soft_results, save_path=None):
    fig = plt.figure(figsize=(10, 6))
    gs = gridspec.GridSpec(2, 3, hspace=0.38, wspace=0.32,
                           top=0.88, bottom=0.08, left=0.06, right=0.97)

    legend_handles = []
    legend_labels = []

    epochs_h, mean_nsf_h, std_nsf_h = aggregate_history(hard_results, 'sigma_f')
    if mean_nsf_h.ndim > 1:
        mean_nsf_h = mean_nsf_h[:, 0]
        std_nsf_h = std_nsf_h[:, 0]
    epochs_s, mean_nsf_s, std_nsf_s = aggregate_history(soft_results, 'sigma_f')
    if mean_nsf_s.ndim > 1:
        mean_nsf_s = mean_nsf_s[:, 0]
        std_nsf_s = std_nsf_s[:, 0]

    # (a) 总损失收敛曲线
    ax2 = fig.add_subplot(gs[0, 0])
    _, mean_loss_h, std_loss_h = aggregate_history(hard_results, 'loss')
    _, mean_loss_s, std_loss_s = aggregate_history(soft_results, 'loss')

    ax2.semilogy(epochs_h, mean_loss_h, color=COLORS['hard'], linewidth=1.8)
    ax2.fill_between(epochs_h, np.maximum(mean_loss_h - std_loss_h, 1e-12),
                     mean_loss_h + std_loss_h, color=COLORS['hard'], alpha=0.15)
    ax2.semilogy(epochs_s, mean_loss_s, color=COLORS['soft'], linewidth=1.8)
    ax2.fill_between(epochs_s, np.maximum(mean_loss_s - std_loss_s, 1e-12),
                     mean_loss_s + std_loss_s, color=COLORS['soft'], alpha=0.15)

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('PDE Loss')
    ax2.set_xlim(0, max(epochs_h[-1], epochs_s[-1]))
    add_panel_label(ax2, '(a)')

    # (b) νΣ_f 收敛曲线
    ax1 = fig.add_subplot(gs[0, 1])

    line_h, = ax1.plot(epochs_h, mean_nsf_h, color=COLORS['hard'],
                       linewidth=1.8, label='Hard')
    if not any('Hard' in l for l in legend_labels):
        legend_handles.append(line_h)
        legend_labels.append('Hard')
    ax1.fill_between(epochs_h, mean_nsf_h - std_nsf_h, mean_nsf_h + std_nsf_h,
                     color=COLORS['hard'], alpha=0.15)

    line_s, = ax1.plot(epochs_s, mean_nsf_s, color=COLORS['soft'],
                       linewidth=1.8, label='Soft')
    if not any('Soft' in l for l in legend_labels):
        legend_handles.append(line_s)
        legend_labels.append('Soft')
    ax1.fill_between(epochs_s, mean_nsf_s - std_nsf_s, mean_nsf_s + std_nsf_s,
                     color=COLORS['soft'], alpha=0.15)

    ref_line, = ax1.plot([epochs_h[0], epochs_h[-1]], [TRUE_NU_SIGMA_F, TRUE_NU_SIGMA_F],
                         color=COLORS['true'], linestyle='--', linewidth=1.5,
                         label='Reference')
    if not any('Reference' in l for l in legend_labels):
        legend_handles.append(ref_line)
        legend_labels.append('Reference')

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel(r'$\nu\Sigma_f$ (cm$^{-1}$)')
    ax1.set_xlim(0, max(epochs_h[-1], epochs_s[-1]))
    add_panel_label(ax1, '(b)')

    # (c) νΣ_f 推断相对误差柱状图（原图f内容）
    ax3 = fig.add_subplot(gs[0, 2])
    hard_nsf_final = np.array([cs['nu_sigma_f'][0] for cs in hard_results['cs']])
    soft_nsf_final = np.array([cs['nu_sigma_f'][0] for cs in soft_results['cs']])
    err_hard = np.abs(hard_nsf_final - TRUE_NU_SIGMA_F) / TRUE_NU_SIGMA_F * 100
    err_soft = np.abs(soft_nsf_final - TRUE_NU_SIGMA_F) / TRUE_NU_SIGMA_F * 100
    width = 0.3
    x_pos = np.array([0])

    bars1 = ax3.bar(x_pos - width / 2, [err_hard.mean()], width,
                    yerr=[err_hard.std()], color=COLORS['hard'], alpha=0.7,
                    capsize=5, edgecolor='black', linewidth=0.5)
    bars2 = ax3.bar(x_pos + width / 2, [err_soft.mean()], width,
                    yerr=[err_soft.std()], color=COLORS['soft'], alpha=0.7,
                    capsize=5, edgecolor='black', linewidth=0.5)

    ax3.set_xticks([])
    ax3.set_ylabel(r'|$\nu\Sigma_{f,PINN} - \nu\Sigma_{f,ref}$| (%)')
    ax3.set_ylim(0, max(err_hard.mean() + err_hard.std(),
                        err_soft.mean() + err_soft.std()) * 1.5)
    add_panel_label(ax3, '(c)')

    # (d) 标量通量分布对比
    ax4 = fig.add_subplot(gs[1, 0])
    x_ref = hard_results['flux'][0]['x_ref']
    phi_ref = hard_results['flux'][0]['phi_ref']
    x_pred = hard_results['flux'][0]['x']

    hard_phi_pred = np.mean([f['phi_pred'] for f in hard_results['flux']], axis=0)
    soft_phi_pred = np.mean([f['phi_pred'] for f in soft_results['flux']], axis=0)
    hard_phi_std = np.std([f['phi_pred'] for f in hard_results['flux']], axis=0)
    soft_phi_std = np.std([f['phi_pred'] for f in soft_results['flux']], axis=0)

    y_max = max(phi_ref.max(), hard_phi_pred.max(), soft_phi_pred.max()) * 1.15

    line_ref2, = ax4.plot(x_ref, phi_ref, linestyle='--', linewidth=2,
                          color=COLORS['true'], label='Reference', zorder=3)
    if not any('Reference' in l for l in legend_labels):
        legend_handles.append(line_ref2)
        legend_labels.append('Reference')

    ax4.plot(x_pred, hard_phi_pred, color=COLORS['hard'], linewidth=1.5, zorder=2)
    ax4.fill_between(x_pred, hard_phi_pred - hard_phi_std, hard_phi_pred + hard_phi_std,
                     color=COLORS['hard'], alpha=0.15)
    ax4.plot(x_pred, soft_phi_pred, color=COLORS['soft'], linewidth=1.5, zorder=2)
    ax4.fill_between(x_pred, soft_phi_pred - soft_phi_std, soft_phi_pred + soft_phi_std,
                     color=COLORS['soft'], alpha=0.15)

    for xi in [0.5, 0.6]:
        ax4.axvline(xi, color=COLORS['gray'], linestyle='--', linewidth=0.8, alpha=0.7)

    ax4.set_xlabel(r'$x$ (cm)')
    ax4.set_ylabel(r'$\phi(x)$ ')
    ax4.set_xlim(0, 1.0)
    ax4.set_ylim(0, y_max)
    add_panel_label(ax4, '(d)')

    # 密网格评估（供图e/f使用，同时用于统计）
    x_fine = np.linspace(0, 1.0, 1000)
    phi_ref_fine = np.interp(x_fine, x_ref, phi_ref)

    # Hard 密网格
    hard_phi_fine_list = []
    hard_use_interp = False
    for ckpt_path in hard_results.get('ckpt_paths', []):
        if ckpt_path:
            phi_fine, err = evaluate_pinn_dense(ckpt_path, x_fine)
            if phi_fine is not None:
                hard_phi_fine_list.append(phi_fine)
            else:
                print(f"  [Hard] {os.path.basename(ckpt_path)}: 密网格重评估失败({err})")
                hard_use_interp = True
                break
    if len(hard_phi_fine_list) > 0 and not hard_use_interp:
        hard_phi_fine = np.mean(hard_phi_fine_list, axis=0)
        print(f"  [Hard] 密网格重评估 ({len(hard_phi_fine_list)} runs)")
    else:
        hard_phi_fine = np.mean([
            np.interp(x_fine, f['x'], f['phi_pred']) for f in hard_results['flux']
        ], axis=0)
        print(f"  [Hard] 使用稀疏预测线性插值（警告：误差可能不准确）")

    # Soft 密网格
    soft_phi_fine_list = []
    soft_use_interp = False
    for ckpt_path in soft_results.get('ckpt_paths', []):
        if ckpt_path:
            phi_fine, err = evaluate_pinn_dense(ckpt_path, x_fine)
            if phi_fine is not None:
                soft_phi_fine_list.append(phi_fine)
            else:
                print(f"  [Soft] {os.path.basename(ckpt_path)}: 密网格重评估失败({err})")
                soft_use_interp = True
                break
    if len(soft_phi_fine_list) > 0 and not soft_use_interp:
        soft_phi_fine = np.mean(soft_phi_fine_list, axis=0)
        print(f"  [Soft] 密网格重评估 ({len(soft_phi_fine_list)} runs)")
    else:
        soft_phi_fine = np.mean([
            np.interp(x_fine, f['x'], f['phi_pred']) for f in soft_results['flux']
        ], axis=0)
        print(f"  [Soft] 使用稀疏预测线性插值（警告：误差可能不准确）")

    rel_err_hard = np.abs(hard_phi_fine - phi_ref_fine) / (np.abs(phi_ref_fine) + 1e-12) * 100
    rel_err_soft = np.abs(soft_phi_fine - phi_ref_fine) / (np.abs(phi_ref_fine) + 1e-12) * 100

    # (e) Hard 通量相对误差（独立子图）
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.semilogy(x_fine, rel_err_hard, color=COLORS['hard'], linewidth=1.3, label='Hard')
    for xi in [0.5, 0.6]:
        ax5.axvline(xi, color=COLORS['gray'], linestyle='--', linewidth=0.8, alpha=0.7)
    ax5.set_xlabel(r'$x$ (cm)')
    ax5.set_ylabel(r'|$\phi_{PINN} - \phi_{ref}$| / $\phi_{ref}$ (%)')
    ax5.set_xlim(0, 1.0)
    ax5.set_title('Hard', fontsize=10, color=COLORS['hard'], pad=3)
    add_panel_label(ax5, '(e)')

    # (f) Soft 通量相对误差（独立子图）
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.semilogy(x_fine, rel_err_soft, color=COLORS['soft'], linewidth=1.3, label='Soft')
    for xi in [0.5, 0.6]:
        ax6.axvline(xi, color=COLORS['gray'], linestyle='--', linewidth=0.8, alpha=0.7)
    ax6.set_xlabel(r'$x$ (cm)')
    ax6.set_ylabel(r'|$\phi_{PINN} - \phi_{ref}$| / $\phi_{ref}$ (%)')
    ax6.set_xlim(0, 1.0)
    ax6.set_title('Soft', fontsize=10, color=COLORS['soft'], pad=3)
    add_panel_label(ax6, '(f)')

    # 统一图例（仅包含图a/b/d中使用的元素）
    if legend_handles:
        fig.legend(handles=legend_handles, labels=legend_labels,
                   loc='lower center',
                   bbox_to_anchor=(0.5, 0.915),
                   ncol=len(legend_handles),
                   fontsize=9.5,
                   frameon=True,
                   edgecolor='black',
                   fancybox=False,
                   borderpad=0.6,
                   handlelength=2.5,
                   columnspacing=2.0)

    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.3)
        print(f"  Saved: {save_path}")
    plt.close()

    # 计算密网格通量误差统计（供后续输出使用）
    hard_fine_rmse = np.sqrt(np.mean((hard_phi_fine - phi_ref_fine)**2))
    hard_fine_max = np.max(np.abs(hard_phi_fine - phi_ref_fine))
    soft_fine_rmse = np.sqrt(np.mean((soft_phi_fine - phi_ref_fine)**2))
    soft_fine_max = np.max(np.abs(soft_phi_fine - phi_ref_fine))
    
    # 归一化（相对于参考解均值）
    phi_ref_mean = np.mean(np.abs(phi_ref_fine))
    if phi_ref_mean > 1e-12:
        hard_fine_rmse_rel = hard_fine_rmse / phi_ref_mean * 100
        hard_fine_max_rel = hard_fine_max / phi_ref_mean * 100
        soft_fine_rmse_rel = soft_fine_rmse / phi_ref_mean * 100
        soft_fine_max_rel = soft_fine_max / phi_ref_mean * 100
    else:
        hard_fine_rmse_rel = 0.0
        hard_fine_max_rel = 0.0
        soft_fine_rmse_rel = 0.0
        soft_fine_max_rel = 0.0
    
    fine_stats = {
        'hard_rmse': hard_fine_rmse_rel,
        'hard_max': hard_fine_max_rel,
        'soft_rmse': soft_fine_rmse_rel,
        'soft_max': soft_fine_max_rel,
        'used_dense': len(hard_phi_fine_list) > 0 and not hard_use_interp and len(soft_phi_fine_list) > 0 and not soft_use_interp
    }
    
    return fig, fine_stats


def print_statistics(hard_results, soft_results, fine_stats=None):
    hard_nsf = np.array([cs['nu_sigma_f'][0] for cs in hard_results['cs']])
    soft_nsf = np.array([cs['nu_sigma_f'][0] for cs in soft_results['cs']])
    print("=" * 70)
    print("FINAL INFERRED νΣ_f (Fuel) STATISTICS")
    print("=" * 70)
    print(f"  True value:     {TRUE_NU_SIGMA_F:.4f}")
    print(f"  Hard Mean±Std:  {hard_nsf.mean():.4f} ± {hard_nsf.std():.4f} "
          f"(err={abs(hard_nsf.mean()-TRUE_NU_SIGMA_F)/TRUE_NU_SIGMA_F*100:.2f}%)")
    print(f"  Soft Mean±Std:  {soft_nsf.mean():.4f} ± {soft_nsf.std():.4f} "
          f"(err={abs(soft_nsf.mean()-TRUE_NU_SIGMA_F)/TRUE_NU_SIGMA_F*100:.2f}%)")
    print("=" * 70)
    print(f"\n  {'Seed':<10} {'Hard νΣ_f':<15} {'Soft νΣ_f':<15} "
          f"{'Hard err(%)':<15} {'Soft err(%)':<15}")
    print("-" * 70)
    for i in range(len(hard_nsf)):
        h_err = abs(hard_nsf[i] - TRUE_NU_SIGMA_F) / TRUE_NU_SIGMA_F * 100
        s_err = abs(soft_nsf[i] - TRUE_NU_SIGMA_F) / TRUE_NU_SIGMA_F * 100
        print(f"  Run {i+1:<5} {hard_nsf[i]:<15.4f} {soft_nsf[i]:<15.4f} "
              f"{h_err:<15.2f} {s_err:<15.2f}")

    # ============================================================
    # 新增：输出 通量RMSE(%), 最大通量误差(%), νΣ_f反演参数误差(%) 汇总
    # ============================================================
    print("\n" + "=" * 70)
    print("SUMMARY: 通量RMSE(%) | 最大通量误差(%) | νΣ_f反演参数误差(%)")
    print("=" * 70)
    print(f"{'Strategy':<15} {'通量RMSE(%)':<18} {'最大通量误差(%)':<18} {'νΣ_f反演误差(%)':<18}")
    print("-" * 70)

    # νΣ_f 反演误差
    nsf_err_hard = np.abs(hard_nsf - TRUE_NU_SIGMA_F) / TRUE_NU_SIGMA_F * 100
    nsf_err_hard_mean = nsf_err_hard.mean()
    nsf_err_hard_std = nsf_err_hard.std()
    
    nsf_err_soft = np.abs(soft_nsf - TRUE_NU_SIGMA_F) / TRUE_NU_SIGMA_F * 100
    nsf_err_soft_mean = nsf_err_soft.mean()
    nsf_err_soft_std = nsf_err_soft.std()

    # 密网格通量误差（如果可用）
    if fine_stats is not None and fine_stats.get('used_dense', False):
        # 使用密网格重评估的误差
        rmse_hard_mean = fine_stats['hard_rmse']
        rmse_hard_std = 0.0  # 单值，无std
        max_err_hard_mean = fine_stats['hard_max']
        max_err_hard_std = 0.0
        rmse_soft_mean = fine_stats['soft_rmse']
        rmse_soft_std = 0.0
        max_err_soft_mean = fine_stats['soft_max']
        max_err_soft_std = 0.0
        source_note = "（基于密网格1000点重评估）"
    else:
        # 回退：使用 flux_comparison.npz 中的数据（可能是测量点）
        source_note = "（警告：基于测量点，误差可能为零）"
        hard_rmse_list = []
        hard_max_err_list = []
        for f in hard_results['flux']:
            if 'phi_ref' in f and 'phi_pred' in f:
                phi_ref = f['phi_ref']
                phi_pred = f['phi_pred']
                min_len = min(len(phi_ref), len(phi_pred))
                phi_ref = phi_ref[:min_len]
                phi_pred = phi_pred[:min_len]
                rmse = np.sqrt(np.mean((phi_pred - phi_ref) ** 2))
                phi_ref_mean = np.mean(np.abs(phi_ref))
                if phi_ref_mean > 1e-12:
                    rmse_rel = rmse / phi_ref_mean * 100
                    max_err_rel = np.max(np.abs(phi_pred - phi_ref)) / phi_ref_mean * 100
                else:
                    rmse_rel = 0.0
                    max_err_rel = 0.0
                hard_rmse_list.append(rmse_rel)
                hard_max_err_list.append(max_err_rel)

        if hard_rmse_list:
            rmse_hard_mean = np.mean(hard_rmse_list)
            rmse_hard_std = np.std(hard_rmse_list)
            max_err_hard_mean = np.mean(hard_max_err_list)
            max_err_hard_std = np.std(hard_max_err_list)
        else:
            rmse_hard_mean = None
            rmse_hard_std = 0.0
            max_err_hard_mean = None
            max_err_hard_std = 0.0

        soft_rmse_list = []
        soft_max_err_list = []
        for f in soft_results['flux']:
            if 'phi_ref' in f and 'phi_pred' in f:
                phi_ref = f['phi_ref']
                phi_pred = f['phi_pred']
                min_len = min(len(phi_ref), len(phi_pred))
                phi_ref = phi_ref[:min_len]
                phi_pred = phi_pred[:min_len]
                rmse = np.sqrt(np.mean((phi_pred - phi_ref) ** 2))
                phi_ref_mean = np.mean(np.abs(phi_ref))
                if phi_ref_mean > 1e-12:
                    rmse_rel = rmse / phi_ref_mean * 100
                    max_err_rel = np.max(np.abs(phi_pred - phi_ref)) / phi_ref_mean * 100
                else:
                    rmse_rel = 0.0
                    max_err_rel = 0.0
                soft_rmse_list.append(rmse_rel)
                soft_max_err_list.append(max_err_rel)

        if soft_rmse_list:
            rmse_soft_mean = np.mean(soft_rmse_list)
            rmse_soft_std = np.std(soft_rmse_list)
            max_err_soft_mean = np.mean(soft_max_err_list)
            max_err_soft_std = np.std(soft_max_err_list)
        else:
            rmse_soft_mean = None
            rmse_soft_std = 0.0
            max_err_soft_mean = None
            max_err_soft_std = 0.0

    # 格式化输出



    print(f"{'Hard':<15} {rmse_hard_mean:.4f}±{rmse_hard_std:.4f} {max_err_hard_mean:.4f}±{max_err_hard_std:.4f}  {nsf_err_hard_mean:.4f}±{nsf_err_hard_std:.4f}")
    print(f"{'soft':<15} {rmse_soft_mean:.4f}±{rmse_soft_std:.4f} {max_err_soft_mean:.4f}±{max_err_soft_std:.4f}  {nsf_err_soft_mean:.4f}±{nsf_err_soft_std:.4f}")


    print("-" * 70)
    print(f"注: {source_note}")
    print("    通量RMSE     = sqrt(mean((φ_PINN - φ_ref)²)) / mean(|φ_ref|) × 100%")
    print("    最大通量误差 = max|φ_PINN - φ_ref| / mean(|φ_ref|) × 100%")
    print("    νΣ_f反演误差 = |νΣ_f_PINN - νΣ_f_true| / νΣ_f_true × 100%")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Plot inverse problem summary (2x3) — Academic PDF')
    parser.add_argument('--base_dir', type=str, default='.',
                        help='Results root directory')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (default: base_dir/figures)')
    args = parser.parse_args()

    output_dir = args.output_dir or "."
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("INVERSE PROBLEM SUMMARY FIGURE (2x3) — Academic PDF")
    print("=" * 70)
    print(f"  Base directory:   {args.base_dir}")
    print(f"  Output directory: {output_dir}\n")

    print("[Loading] Hard-constrained results...")
    hard_results = load_from_folder_list("./inverse_results_hard", HARD_FOLDERS)
    print("[Loading] Soft-constrained results...")
    soft_results = load_from_folder_list("./inverse_results_soft", SOFT_FOLDERS)

    if len(hard_results['history']) == 0 or len(soft_results['history']) == 0:
        print("\nERROR: No results loaded. Please check --base_dir path.")
        print(f"Expected folders under: {args.base_dir}")
        return

    print("\n[Plotting] Summary figure (2x3)...")
    fig, fine_stats = plot_summary_figure(
        hard_results, soft_results,
        save_path=os.path.join(output_dir, 'fig_summary_2x3.pdf'))

    print("\n[Statistics]")
    print_statistics(hard_results, soft_results, fine_stats)
    print(f"\nAll figures saved to: {output_dir}")
    print("Done!")


if __name__ == '__main__':
    main()