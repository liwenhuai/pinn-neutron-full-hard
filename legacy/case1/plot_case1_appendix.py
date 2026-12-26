#!/usr/bin/env python3
"""
plot_case1_appendix.py — CASE1 附录敏感性组图（2张图）
修改(v3): 从 tag 解析 n_hidden，修复 .pt 加载时的 size mismatch。
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import os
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


def generate_gauss_quadrature(order, device):
    mu, w = leggauss(order)
    return torch.tensor(mu, dtype=torch.float32, device=device), \
           torch.tensor(w, dtype=torch.float32, device=device)


def build_tag(Q0=1.0, Q1=1.0, mode='all_soft', vacuum_mode='mask',
              SN=16, NIN=4000, HID=256, BSR=0.1, lr=1e-3, delta=0.05):
    return (f"{int(Q0)}{int(Q1)}_{mode}_{vacuum_mode}_SN{SN}_NIN{NIN}_HID{HID}_"
            f"BSR{int(BSR * 100)}_LR{int(lr * 10000)}_Dta{int(delta * 100)}")


def load_npz(tag, base_dir, fname='rls.npz'):
    path = os.path.join(base_dir, tag, fname)
    return dict(np.load(path)) if os.path.exists(path) else None


def _parse_tag(tag):
    parts = tag.split('_')
    sn_idx = next(i for i, p in enumerate(parts) if p.startswith('SN'))
    vacuum_mode = parts[sn_idx - 1]
    mode = '_'.join(parts[1:sn_idx - 1])
    return mode, vacuum_mode


def _parse_n_hidden_from_tag(tag):
    """从 tag 字符串解析 HID 值，默认 256"""
    m = re.search(r'_HID(\d+)_', tag)
    return int(m.group(1)) if m else 256


def compute_rmse_from_pt(tag, base_dir, ref_data,
                         bc_x0='R', bc_x1='V', delta=0.05,
                         fourier_dim=64, quad_order_eval=32):
    """
    从 rls_final_ckpt.pt 重新加载模型，计算参考数据上的相对 RMSE。
    n_hidden 自动从 tag 解析。
    """
    ckpt_path = os.path.join(base_dir, tag, 'rls_final_ckpt.pt')
    if not os.path.exists(ckpt_path):
        print(f"[Reload] Missing checkpoint: {ckpt_path}")
        return None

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

    if ref_data is None:
        return None

    with torch.no_grad():
        x_ref = torch.tensor(ref_data['x'], dtype=torch.float32, device=device)
        phi_ref = torch.tensor(ref_data['scalar_flux'], dtype=torch.float32, device=device)
        N_ref = x_ref.shape[0]
        psi_rep = model(
            x_ref.repeat_interleave(len(mu_eval)),
            mu_eval.repeat(N_ref),
            apply_vacuum=apply_vacuum_hard
        )
        psi_mat = psi_rep.reshape(N_ref, len(mu_eval))
        phi_pinn = torch.sum(psi_mat * w_eval.unsqueeze(0), dim=1)
        rel_rmse = (torch.abs(phi_pinn - phi_ref) / (torch.abs(phi_ref) + 1e-12)).mean().item()
    return rel_rmse


def load_case_data(tag, base_dir, ref_data):
    npz = load_npz(tag, base_dir)
    if npz is None:
        return None
    rel_rmse = compute_rmse_from_pt(tag, base_dir, ref_data)
    return {
        'epoch': npz['epoch'],
        'vac_violation_max': npz['vac_violation_max'],
        'vac_violation_mean': npz['vac_violation_mean'],
        'ref_violation_max': npz['ref_violation_max'],
        'flux_rel_rmse': rel_rmse if rel_rmse is not None else np.nan,
    }


def _final_metrics(data_dict, param_vals):
    xs, rmses, vacs, refs = [], [], [], []
    for v in param_vals:
        d = data_dict.get(v)
        if d is not None and not np.isnan(d['flux_rel_rmse']):
            xs.append(v)
            rmses.append(d['flux_rel_rmse'])
            vacs.append(max(d['vac_violation_max'][-1], 1e-16))
            refs.append(max(d['ref_violation_max'][-1], 1e-16))
    return xs, rmses, vacs, refs


def _plot_param_column(ax_rmse, ax_vac, param_vals, param_name,
                       soft_dict, hard_dict, xlabel,
                       xlog=False, xticks=None):
    for label, color, ddict in [('All-Soft', 'C1', soft_dict),
                                ('All-Hard(Buffer)', 'C2', hard_dict)]:
        xs, rmses, _, _ = _final_metrics(ddict, param_vals)
        if xs:
            ax_rmse.plot(xs, rmses, 'o-', color=color, label=label, markersize=5)
    ax_rmse.set_ylabel('Final Rel. RMSE')
    ax_rmse.set_title(param_name)
    ax_rmse.set_yscale('log')
    if xlog:
        ax_rmse.set_xscale('log')
    if xticks is not None:
        ax_rmse.set_xticks(xticks)
    ax_rmse.legend(fontsize=8)
    ax_rmse.grid(True, which='both', ls='--', alpha=0.3)

    for label, color, ddict in [('All-Soft', 'C1', soft_dict),
                                ('All-Hard(Buffer)', 'C2', hard_dict)]:
        xs, _, vacs, _ = _final_metrics(ddict, param_vals)
        if xs:
            ax_vac.plot(xs, vacs, 's-', color=color, label=label, markersize=5)
    ax_vac.set_xlabel(xlabel)
    ax_vac.set_ylabel('Final Max Vac Violation')
    ax_vac.set_yscale('log')
    if xlog:
        ax_vac.set_xscale('log')
    if xticks is not None:
        ax_vac.set_xticks(xticks)
    ax_vac.legend(fontsize=8)
    ax_vac.grid(True, which='both', ls='--', alpha=0.3)


def plot_A1_capacity_and_sampling(base_dir, outdir, ref_data):
    base = dict(Q0=1.0, Q1=1.0, SN=16, lr=1e-3, delta=0.05)

    hids = [64, 128, 256, 512,1024]
    soft_hid, hard_hid = {}, {}
    for h in hids:
        soft_hid[h] = load_case_data(build_tag(mode='all_soft', vacuum_mode='mask', HID=h, NIN=4000, BSR=0.1, **base), base_dir, ref_data)
        hard_hid[h] = load_case_data(build_tag(mode='all_hard', vacuum_mode='buffer', HID=h, NIN=4000, BSR=0.1, **base), base_dir, ref_data)

    nins = [1000, 2000, 4000, 8000]
    soft_nin, hard_nin = {}, {}
    for n in nins:
        soft_nin[n] = load_case_data(build_tag(mode='all_soft', vacuum_mode='mask', NIN=n, HID=256, BSR=0.1, **base), base_dir, ref_data)
        hard_nin[n] = load_case_data(build_tag(mode='all_hard', vacuum_mode='buffer', NIN=n, HID=256, BSR=0.1, **base), base_dir, ref_data)

    bsrs = [0.05, 0.10, 0.20, 0.50]
    soft_bsr, hard_bsr = {}, {}
    for b in bsrs:
        soft_bsr[b] = load_case_data(build_tag(mode='all_soft', vacuum_mode='mask', BSR=b, NIN=4000, HID=256, **base), base_dir, ref_data)
        hard_bsr[b] = load_case_data(build_tag(mode='all_hard', vacuum_mode='buffer', BSR=b, NIN=4000, HID=256, **base), base_dir, ref_data)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    fig.suptitle('Appendix A.1: Network Capacity and Sampling Sensitivity', fontsize=13, y=0.98)

    _plot_param_column(axes[0, 0], axes[1, 0], hids, 'Hidden Dimension',
                       soft_hid, hard_hid, 'Hidden Dimension', xticks=hids)
    _plot_param_column(axes[0, 1], axes[1, 1], nins, 'Collocation Points',
                       soft_nin, hard_nin, r'$N_{interior}$', xlog=True, xticks=nins)
    _plot_param_column(axes[0, 2], axes[1, 2], bsrs, 'Boundary Sampling Ratio',
                       soft_bsr, hard_bsr, r'$r_{boundary}$', xticks=bsrs)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(outdir, exist_ok=True)
    plt.savefig(f"{outdir}/figA1_capacity_sampling.pdf", bbox_inches='tight')
    plt.savefig(f"{outdir}/figA1_capacity_sampling.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[A.1] Saved to {outdir}/figA1_capacity_sampling.pdf")


def plot_A2_optimizer_and_buffer(base_dir, outdir, ref_data):
    base = dict(Q0=1.0, Q1=1.0, SN=16, NIN=4000, HID=256, BSR=0.1)

    lrs = [1e-4, 5e-4, 1e-3, 5e-3]
    soft_lr, hard_lr = {}, {}
    for lr in lrs:
        soft_lr[lr] = load_case_data(build_tag(mode='all_soft', vacuum_mode='mask', lr=lr, delta=0.05, **base), base_dir, ref_data)
        hard_lr[lr] = load_case_data(build_tag(mode='all_hard', vacuum_mode='buffer', lr=lr, delta=0.05, **base), base_dir, ref_data)

    deltas = [0.02, 0.05, 0.10, 0.20]
    soft_ref = load_case_data(build_tag(mode='all_soft', vacuum_mode='mask', delta=0.05, lr=1e-3, **base), base_dir, ref_data)
    hard_delta = {}
    for dta in deltas:
        hard_delta[dta] = load_case_data(build_tag(mode='all_hard', vacuum_mode='buffer', delta=dta, lr=1e-3, **base), base_dir, ref_data)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    fig.suptitle('Appendix A.2: Optimizer and Buffer Design Sensitivity', fontsize=13, y=0.98)

    _plot_param_column(axes[0, 0], axes[1, 0], lrs, 'Learning Rate',
                       soft_lr, hard_lr, 'Learning Rate')

    ax = axes[0, 1]
    if soft_ref is not None and not np.isnan(soft_ref['flux_rel_rmse']):
        ax.axhline(soft_ref['flux_rel_rmse'], color='C1', ls='--', lw=2, label='All-Soft (ref)')
    xs, ys = [], []
    for dta in deltas:
        d = hard_delta.get(dta)
        if d is not None and not np.isnan(d['flux_rel_rmse']):
            xs.append(dta)
            ys.append(d['flux_rel_rmse'])
    if xs:
        ax.plot(xs, ys, 'o-', color='C2', label='All-Hard(Buffer)', markersize=5)
    ax.set_ylabel('Final Rel. RMSE')
    ax.set_title(r'Buffer Width $\delta$')
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    ax.grid(True, which='both', ls='--', alpha=0.3)

    ax = axes[1, 1]
    if soft_ref is not None:
        ax.axhline(max(soft_ref['vac_violation_max'][-1], 1e-16), color='C1', ls='--', lw=2, label='All-Soft (ref)')
    xs, ys = [], []
    for dta in deltas:
        d = hard_delta.get(dta)
        if d is not None:
            xs.append(dta)
            ys.append(max(d['vac_violation_max'][-1], 1e-16))
    if xs:
        ax.plot(xs, ys, 's-', color='C2', label='All-Hard(Buffer)', markersize=5)
    ax.set_xlabel(r'Buffer Width $\delta$')
    ax.set_ylabel('Final Max Vac Violation')
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    ax.grid(True, which='both', ls='--', alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"{outdir}/figA2_optimizer_buffer.pdf", bbox_inches='tight')
    plt.savefig(f"{outdir}/figA2_optimizer_buffer.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[A.2] Saved to {outdir}/figA2_optimizer_buffer.pdf")


def main():
    parser = argparse.ArgumentParser(description='Plot CASE1 appendix sensitivity figures (grouped, with .pt reload)')
    parser.add_argument('--base_dir', type=str, default='.', help='Root dir containing result folders')
    parser.add_argument('--outdir', type=str, default='figures', help='Output directory')
    parser.add_argument('--ref', type=str, default='openmc_case1A_RV_11.npz', help='Correct OpenMC reference npz')
    args = parser.parse_args()

    ref_data = dict(np.load(args.ref)) if os.path.exists(args.ref) else None
    if ref_data:
        print(f"Loaded reference: {args.ref}")
    else:
        print(f"Warning: reference {args.ref} not found. RMSE will be NaN.")

    os.makedirs(args.outdir, exist_ok=True)
    plot_A1_capacity_and_sampling(args.base_dir, args.outdir, ref_data)
    plot_A2_optimizer_and_buffer(args.base_dir, args.outdir, ref_data)
    print(f"\nAll appendix figures saved to {args.outdir}/")


if __name__ == '__main__':
    main()
