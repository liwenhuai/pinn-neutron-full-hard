#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
draw_case6_compare.py

2D 四区域反问题三方法对比绘图：Hard-IE / Hard-CHAR / Soft（3x4 子图布局）

关键设计：三方法训练长度不一致（IE=40000, CHAR=20000, Soft=40000），
统一以 --max-epoch（默认 20000）为截断点：
    - 历史曲线（反演参数/误差/损失）一律截断到 max-epoch；
    - 通量与误差分布使用 max-epoch 处的 checkpoint 重建模型评估
      （inverse_ckpt_epoch_{max_epoch}.pt；缺失时取不超过它的最近 ckpt，
       再缺失回退 inverse_output.npz 并在标题注明）。

布局：
    (a) nuSigma_f0 反演收敛  (b) 参数相对误差  (c) PDE/Meas 损失  (d) 参考通量
    (e) IE 通量   (f) CHAR 通量   (g) Soft 通量   (h) 对角线剖面 ★
    (i) IE 误差   (j) CHAR 误差   (k) Soft 误差   (l) 对角线误差 ★

运行依赖：与 net2d_4region.py 同目录运行（用于重建模型）。

典型用法：
python draw_case6_compare.py \
    --ref sn_2d_reference.npz --base-dir case2d_inverse_results \
    --hard-ie-dirs   2d_inverse_hard_ie_seed20   2d_inverse_hard_ie_seed30 \
    --hard-char-dirs 2d_inverse_hard_char_seed20 2d_inverse_hard_char_seed30 \
    --soft-dirs      2d_inverse_all_soft_seed20  2d_inverse_all_soft_seed30 \
    --max-epoch 20000 --output case6_inverse_compare_3x4.pdf
"""

import os
import re
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import RegularGridInterpolator

import torch
from numpy.polynomial.legendre import roots_legendre

from net2d_4region import HardInterfaceNet2D, SoftInterfaceNet2D

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 三方法统一样式（与全套脚本一致，灰度打印可辨）
STYLE = {
    'ie':   dict(color='#1f77b4', ls='-',  marker='o', label='Hard-IE'),
    'char': dict(color='#2ca02c', ls='--', marker='^', label='Hard-CHAR'),
    'soft': dict(color='#d62728', ls=':',  marker='s', label='Soft'),
}


# ============================================================
# 2D 求积生成（与 inverse_2d_4region.py 严格一致）
# ============================================================
def generate_angles_2d(sn_order, angle_method='standard_sn'):
    if angle_method == 'standard_sn':
        xi, wi = roots_legendre(sn_order)
        angles_q1 = (xi + 1) * np.pi / 4
        weights_q1 = wi * np.pi / 4
        all_angles = np.concatenate([angles_q1, np.pi - angles_q1,
                                     np.pi + angles_q1, 2 * np.pi - angles_q1])
        w = np.concatenate([weights_q1] * 4)
    elif angle_method == 'uniform':
        all_angles = np.linspace(0, 2 * np.pi, sn_order + 1)[:-1] + np.pi / sn_order
        w = np.full(sn_order, 2 * np.pi / sn_order)
    else:
        raise ValueError(f'Unknown angle_method: {angle_method}')
    return np.cos(all_angles), np.sin(all_angles), w


# ============================================================
# 数据加载
# ============================================================
def resolve_case_dir(case_name, base_dir):
    if os.path.isdir(case_name):
        return case_name
    candidate = os.path.join(base_dir, case_name)
    if os.path.isdir(candidate):
        return candidate
    raise FileNotFoundError(f'Case dir not found: {case_name} or {candidate}')


def load_reference(ref_path):
    ref_npz = np.load(ref_path)
    phi_ref = ref_npz['scalar_flux'] if 'scalar_flux' in ref_npz else ref_npz['phi']
    phi_ref_norm = phi_ref / (np.mean(phi_ref) + 1e-12)
    keff_ref = float(ref_npz['keff']) if 'keff' in ref_npz else np.nan
    return ref_npz['x'], ref_npz['y'], phi_ref_norm, keff_ref


def interpolate_to_ref(phi, xs, ys, x_ref, y_ref):
    if phi.shape == (len(x_ref), len(y_ref)):
        return phi
    interp = RegularGridInterpolator((xs, ys), phi, bounds_error=False, fill_value=None)
    X, Y = np.meshgrid(x_ref, y_ref, indexing='ij')
    pts = np.stack([X.ravel(), Y.ravel()], axis=-1)
    return interp(pts).reshape(len(x_ref), len(y_ref))


def load_history(case_dir):
    """优先 inverse_history.npz；缺失时从最新 checkpoint 的 'history' 提取。"""
    hist_path = os.path.join(case_dir, 'inverse_history.npz')
    if os.path.exists(hist_path):
        npz = np.load(hist_path)
        return {k: npz[k] for k in npz.files}
    ckpts = sorted(glob.glob(os.path.join(case_dir, 'inverse_ckpt_epoch_*.pt')))
    if ckpts:
        ckpt = torch.load(ckpts[-1], map_location='cpu')
        h = ckpt.get('history', [])
        if h:
            keys = h[0].keys()
            return {k: np.array([x[k] for x in h]) for k in keys}
    return None


def find_ckpt_at_epoch(case_dir, max_epoch):
    """找 epoch 不超过 max_epoch 的最大 checkpoint。"""
    best, best_ep = None, -1
    for p in glob.glob(os.path.join(case_dir, 'inverse_ckpt_epoch_*.pt')):
        m = re.search(r'epoch_(\d+)', p)
        if m:
            ep = int(m.group(1))
            if ep <= max_epoch and ep > best_ep:
                best, best_ep = p, ep
    return best, best_ep


def build_model_from_ckpt(ckpt):
    """按 checkpoint 中的 args 重建模型并加载权重。"""
    a = ckpt['args']
    common = dict(x_end=a['x_end'], y_end=a['y_end'],
                  interfaces_x=a['interfaces_x'], interfaces_y=a['interfaces_y'],
                  fourier_dim=a['fourier_dim'], n_hidden=a['n_hidden'],
                  n_layers=a['n_layers'], sigma=a['fourier_sigma'])
    if a.get('bc_mode', 'all_hard_buffer') != 'all_soft':
        try:
            model = HardInterfaceNet2D(
                bc_left=a['bc_left'], bc_right=a['bc_right'],
                bc_bottom=a['bc_bottom'], bc_top=a['bc_top'],
                sigma_t=a['sigma_t'], sigma_s=a['sigma_s'],
                nu_sigma_f=a['nu_sigma_f'],
                bc_mode='all_hard_buffer', delta=a['delta'],
                vacuum_mode=a.get('vacuum_mode', 'ie'),
                **common).to(device)
        except TypeError:
            model = HardInterfaceNet2D(
                bc_left=a['bc_left'], bc_right=a['bc_right'],
                bc_bottom=a['bc_bottom'], bc_top=a['bc_top'],
                sigma_t=a['sigma_t'], sigma_s=a['sigma_s'],
                nu_sigma_f=a['nu_sigma_f'],
                bc_mode='all_hard_buffer', delta=a['delta'],
                **common).to(device)
    else:
        model = SoftInterfaceNet2D(**common).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, a


@torch.no_grad()
def eval_flux_at_ckpt(ckpt_path, nx=100, ny=100, chunk=4000):
    """用 checkpoint 的模型与求积评估标通量网格。"""
    ckpt = torch.load(ckpt_path, map_location=device)
    model, a = build_model_from_ckpt(ckpt)
    mu_x, mu_y, w = generate_angles_2d(a.get('sn_order', 8),
                                       a.get('angle_method', 'standard_sn'))
    mu_x = torch.tensor(mu_x, device=device, dtype=torch.float32)
    mu_y = torch.tensor(mu_y, device=device, dtype=torch.float32)
    w = torch.tensor(w, device=device, dtype=torch.float32)
    n_ang = len(w)

    x_eval = torch.linspace(0, a['x_end'], nx, device=device)
    y_eval = torch.linspace(0, a['y_end'], ny, device=device)
    X, Y = torch.meshgrid(x_eval, y_eval, indexing='ij')
    xf, yf = X.reshape(-1), Y.reshape(-1)

    phi = torch.empty(xf.shape[0], device=device)
    for i in range(0, xf.shape[0], chunk):
        xc, yc = xf[i:i + chunk], yf[i:i + chunk]
        n_c = xc.shape[0]
        psi = model(xc.repeat_interleave(n_ang), yc.repeat_interleave(n_ang),
                    mu_x.repeat(n_c), mu_y.repeat(n_c))
        phi[i:i + chunk] = torch.sum(psi.reshape(n_c, n_ang) * w.unsqueeze(0), dim=1)
    phi = (phi / phi.mean()).reshape(nx, ny).cpu().numpy()
    nu = float(ckpt['nu_sigma_f_0'])
    return x_eval.cpu().numpy(), y_eval.cpu().numpy(), phi, nu


def load_case(case_name, base_dir, x_ref, y_ref, phi_ref_norm, max_epoch):
    case_dir = resolve_case_dir(case_name, base_dir)
    history = load_history(case_dir)

    ckpt_path, ckpt_ep = find_ckpt_at_epoch(case_dir, max_epoch)
    source_tag = f'ckpt@{ckpt_ep}'
    if ckpt_path is not None:
        xs, ys, phi, nu_inf = eval_flux_at_ckpt(ckpt_path)
    else:
        # 回退：inverse_output.npz（最终模型，标题注明）
        out_path = os.path.join(case_dir, 'inverse_output.npz')
        if not os.path.exists(out_path):
            print(f'[WARN] no ckpt<= {max_epoch} and no output npz in {case_dir}')
            return None
        out = np.load(out_path)
        xs, ys = out['x'], out['y']
        phi = out['scalar_flux'] / (np.mean(out['scalar_flux']) + 1e-12)
        nu_inf = float(out['nu_sigma_f_inferred'])
        source_tag = 'output(final)'

    phi = interpolate_to_ref(phi, xs, ys, x_ref, y_ref)
    print(f'[LOAD] {case_name}: source={source_tag}, nuSf0={nu_inf:.4f}')
    return {'phi_norm': phi, 'history': history,
            'nu_sigma_f_inferred': nu_inf, 'source': source_tag}


def load_group(dirs, base_dir, x_ref, y_ref, phi_ref_norm, max_epoch):
    g = [load_case(d, base_dir, x_ref, y_ref, phi_ref_norm, max_epoch) for d in dirs]
    return [d for d in g if d is not None]


# ============================================================
# 统计工具（带 epoch 截断）
# ============================================================
def truncate_history(hist, max_epoch):
    if hist is None or 'epoch' not in hist:
        return None
    mask = hist['epoch'] <= max_epoch
    return {k: np.asarray(v)[mask] for k, v in hist.items()}


def average_history(data_list, key, max_epoch):
    curves, epochs = [], None
    for d in data_list:
        h = truncate_history(d.get('history'), max_epoch)
        if h is None or key not in h or len(h[key]) == 0:
            continue
        curves.append(np.asarray(h[key], dtype=float))
        if epochs is None:
            epochs = np.asarray(h['epoch'], dtype=float)
    if not curves:
        return None, None, None
    m = min(len(c) for c in curves)
    arr = np.array([c[:m] for c in curves])
    std = arr.std(axis=0) if len(arr) > 1 else np.zeros_like(arr[0])
    return epochs[:m], arr.mean(axis=0), std


def average_flux(data_list):
    return np.mean([d['phi_norm'] for d in data_list], axis=0)


def diag_profile(phi, x, y, n=200):
    interp = RegularGridInterpolator((x, y), phi, bounds_error=False, fill_value=np.nan)
    t = np.linspace(0.0, 1.0, n)
    pts = np.stack([t * x.max(), t * y.max()], axis=-1)
    return t, interp(pts)


def plot_mean_std(ax, ep, mean_c, std_c, st, markevery):
    ax.plot(ep[::markevery], mean_c[::markevery], color=st['color'], ls=st['ls'],
            marker=st['marker'], ms=3.5, lw=1.8, label=st['label'])
    ax.fill_between(ep, mean_c - std_c, mean_c + std_c,
                    color=st['color'], alpha=0.15, linewidth=0)


# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='3x4 comparison for 2D inverse: Hard-IE/CHAR/Soft at unified epoch.')
    parser.add_argument('--ref', type=str, default='sn_2d_reference.npz')
    parser.add_argument('--base-dir', type=str, default='case2d_inverse_results')
    parser.add_argument('--hard-ie-dirs',   type=str, nargs='+', required=True)
    parser.add_argument('--hard-char-dirs', type=str, nargs='+', required=True)
    parser.add_argument('--soft-dirs',      type=str, nargs='+', required=True)
    parser.add_argument('--max-epoch', type=int, default=20000,
                        help='统一对比的 epoch 截断点（默认 20000）')
    parser.add_argument('--true-nu-sigma-f0', type=float, default=None)
    parser.add_argument('--vmax-err', type=float, default=0.5)
    parser.add_argument('--markevery', type=int, default=200)
    parser.add_argument('--output', type=str, default='case6_inverse_compare_3x4.pdf')
    args = parser.parse_args()

    x_ref, y_ref, phi_ref, keff_ref = load_reference(args.ref)
    groups = {}
    for key, dirs in [('ie', args.hard_ie_dirs),
                      ('char', args.hard_char_dirs),
                      ('soft', args.soft_dirs)]:
        dl = load_group(dirs, args.base_dir, x_ref, y_ref, phi_ref, args.max_epoch)
        if dl:
            groups[key] = dl
    if not groups:
        raise RuntimeError('No valid cases loaded.')

    true_nu = args.true_nu_sigma_f0 or 0.8
    extent = [x_ref.min(), x_ref.max(), y_ref.min(), y_ref.max()]
    phi_avg = {k: average_flux(v) for k, v in groups.items()}
    vmax_phi = max([np.max(phi_ref)] + [np.max(p) for p in phi_avg.values()]) * 1.05
    TTT = args.markevery

    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(3, 4, figure=fig, hspace=0.32, wspace=0.30)

    # ================= 第一行：反演收敛诊断（截断到 max-epoch）=================
    # (a) nu_sigma_f[0] 反演收敛
    ax = fig.add_subplot(gs[0, 0])
    for key, dl in groups.items():
        ep, mean_c, std_c = average_history(dl, 'nu_sigma_f_0', args.max_epoch)
        if ep is not None:
            plot_mean_std(ax, ep, mean_c, std_c, STYLE[key], TTT)
    ax.axhline(true_nu, color='k', ls='--', lw=1.5,
               label=rf'True $\nu\Sigma_{{f,0}}$={true_nu:.3f}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'Inferred $\nu\Sigma_{f,0}$')
    ax.set_title(f'(a) Parameter inversion (epoch $\\leq${args.max_epoch})')
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

    # (b) 参数相对误差
    ax = fig.add_subplot(gs[0, 1])
    for key, dl in groups.items():
        ep, mean_c, _ = average_history(dl, 'nu_sigma_f_0', args.max_epoch)
        if ep is not None:
            st = STYLE[key]
            err = np.abs(mean_c - true_nu) / (abs(true_nu) + 1e-12)
            ax.semilogy(ep[::TTT], err[::TTT], color=st['color'], ls=st['ls'],
                        marker=st['marker'], ms=3.5, lw=1.8, label=st['label'])
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'Relative Error of $\nu\Sigma_{f,0}$')
    ax.set_title('(b) Parameter error')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

    # (c) PDE / Meas 损失
    ax = fig.add_subplot(gs[0, 2])
    for key, dl in groups.items():
        st = STYLE[key]
        ep, m_pde, _ = average_history(dl, 'loss_pde', args.max_epoch)
        if ep is not None:
            ax.semilogy(ep[::TTT], m_pde[::TTT] + 1e-16, color=st['color'],
                        ls='-', lw=1.8, label=f'{st["label"]} PDE')
        ep, m_meas, _ = average_history(dl, 'loss_meas', args.max_epoch)
        if ep is not None:
            ax.semilogy(ep[::TTT], m_meas[::TTT] + 1e-16, color=st['color'],
                        ls='--', lw=1.8, label=f'{st["label"]} Meas.')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('(c) Loss history')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(frameon=False, fontsize=9, ncol=2)

    # (d) Reference flux
    ax = fig.add_subplot(gs[0, 3])
    im = ax.imshow(phi_ref.T, extent=extent, origin='lower',
                   cmap='viridis', vmin=0, vmax=vmax_phi)
    ax.set_title('(d) Reference flux')
    ax.set_xlabel(r'$x$ (cm)'); ax.set_ylabel(r'$y$ (cm)')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ================= 第二行：max-epoch 模型通量 + 对角线剖面 =================
    for col, key in enumerate(['ie', 'char', 'soft']):
        if key not in phi_avg:
            continue
        ax = fig.add_subplot(gs[1, col])
        im = ax.imshow(phi_avg[key].T, extent=extent, origin='lower',
                       cmap='viridis', vmin=0, vmax=vmax_phi)
        nu_m = np.mean([d['nu_sigma_f_inferred'] for d in groups[key]])
        src = groups[key][0]['source']
        ax.set_title(f'({chr(101 + col)}) {STYLE[key]["label"]} flux '
                     rf'($\nu\Sigma_f$={nu_m:.3f}, {src})', fontsize=9)
        ax.set_xlabel(r'$x$ (cm)'); ax.set_ylabel(r'$y$ (cm)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (h) 对角线剖面 ★
    ax = fig.add_subplot(gs[1, 3])
    t_d, d_ref = diag_profile(phi_ref, x_ref, y_ref)
    ax.plot(t_d, d_ref, color='k', ls='-.', lw=2, label='Ref.')
    for key in ['ie', 'char', 'soft']:
        if key in phi_avg:
            st = STYLE[key]
            _, d_p = diag_profile(phi_avg[key], x_ref, y_ref)
            ax.plot(t_d, d_p, color=st['color'], ls=st['ls'], lw=1.5,
                    label=st['label'])
    ax.set_xlabel('t (diagonal)')
    ax.set_ylabel(r'$\phi$ (norm.)')
    ax.set_title('(h) Diagonal profile')
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

    # ================= 第三行：误差分布 + 对角线误差 =================
    for col, key in enumerate(['ie', 'char', 'soft']):
        if key not in phi_avg:
            continue
        ax = fig.add_subplot(gs[2, col])
        err = np.abs(phi_avg[key] - phi_ref) / (np.abs(phi_ref) + 1e-12)
        im = ax.imshow(err.T, extent=extent, origin='lower',
                       cmap='hot_r', vmin=0, vmax=args.vmax_err)
        ax.set_title(f'({chr(105 + col)}) {STYLE[key]["label"]} rel. error')
        ax.set_xlabel(r'$x$ (cm)'); ax.set_ylabel(r'$y$ (cm)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (l) 对角线误差 ★
    ax = fig.add_subplot(gs[2, 3])
    for key in ['ie', 'char', 'soft']:
        if key in phi_avg:
            st = STYLE[key]
            _, d_p = diag_profile(phi_avg[key], x_ref, y_ref)
            err_d = np.abs(d_p - d_ref) / (np.abs(d_ref) + 1e-12)
            ax.plot(t_d, err_d, color=st['color'], ls=st['ls'], lw=1.5,
                    label=st['label'])
    ax.set_xlabel('t (diagonal)')
    ax.set_ylabel('Relative error')
    ax.set_title('(l) Diagonal error')
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

    fig.suptitle(f'2D Inverse Comparison @ epoch {args.max_epoch} '
                 f'(IE/Soft trained 40000, CHAR trained 20000; unified cutoff)',
                 fontsize=12, y=0.998)
    plt.savefig(args.output, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)

    # ================= 统计汇总（max-epoch 处）=================
    print('\n' + '=' * 90)
    print(f'SUMMARY @ epoch {args.max_epoch}: 反演参数 | 参数误差(%) | '
          f'通量RMSE(%) | 通量最大误差(%)')
    print('=' * 90)
    phi_ref_mean = np.mean(np.abs(phi_ref))
    for key in ['ie', 'char', 'soft']:
        if key not in groups:
            continue
        dl = groups[key]
        nu_l = [d['nu_sigma_f_inferred'] for d in dl]
        perr = [abs(n - true_nu) / abs(true_nu) * 100 for n in nu_l]
        rmse = [np.sqrt(np.mean((d['phi_norm'] - phi_ref) ** 2)) / phi_ref_mean * 100
                for d in dl]
        merr = [np.max(np.abs(d['phi_norm'] - phi_ref)) / phi_ref_mean * 100
                for d in dl]
        print(f"{STYLE[key]['label']:<10} "
              f"nuSf0={np.mean(nu_l):.4f}±{np.std(nu_l):.4f}  "
              f"paramErr={np.mean(perr):.2f}±{np.std(perr):.2f}%  "
              f"RMSE={np.mean(rmse):.2f}±{np.std(rmse):.2f}%  "
              f"maxErr={np.mean(merr):.2f}±{np.std(merr):.2f}%  "
              f"[{dl[0]['source']}]")
    print('=' * 90)
    print(f'Figure saved to: {args.output}')


if __name__ == '__main__':
    main()
