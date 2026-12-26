#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
draw_case8_inverse_compare.py

3D 八区域反问题三模式对比绘图：Hard-IE / Hard-CHAR / Soft（3x4 子图布局）
每模式支持任意个重复种子（本版按两种子 mean±std 设计；单种子自动退化为无阴影）。

参考解：SN=6 有限差分（sn3d_sN_fd_solver 输出 npz，自动识别），
        同时兼容 OpenMC npz（含 scalar_flux + x/y/z）。

布局（与正问题 draw_case7_3d_mainfigure_sn_compare.py 叙事对齐）：
    第一行（反演收敛诊断）：
        (a) nu_sigma_f[0] 反演收敛（mean±std 阴影）
        (b) 反演参数相对误差（semilogy）
        (c) PDE / Measurement 损失
        (d) Rayleigh 商 k_eff 收敛（叠加 SN-S6 FD 参考线）
    第二行（z=mid 切片通量）：
        (e) SN-S6 (FD) Reference  (f) Hard-IE  (g) Hard-CHAR  (h) Soft
    第三行（z=mid 切片误差 + 对角线）：
        (i) IE err     (j) CHAR err (k) Soft err    (l) 空间对角线剖面

预期数据（inverse_3d_8region_ddp.py 的输出约定）：
    {base-dir}/{case_name}/
        inverse_output.npz   (x,y,z 50^3 scalar_flux, nu_sigma_f_inferred/true, keff)
        inverse_history.npz  (epoch, loss_total, loss_pde, loss_meas, loss_bc,
                              loss_if, loss_keff, k_rayleigh, nu_sigma_f_0, lr)

参考解格式（自动识别）：
    SN-FD npz:  phi(nx,ny,nz), k_eff [+ x,y,z 或 mesh 或 x_end/y_end/z_end]
    OpenMC npz: scalar_flux(或 phi), keff, x, y, z   (ref_order='openmc' 时转置)

典型用法：
python draw_case8_inverse_compare.py \
    --ref sn3d_s6_result_100.npz \
    --base-dir case3d_inverse_results \
    --hard-ie-dirs   3d_inverse_all_hard_buffer_seed20 3d_inverse_all_hard_buffer_seed30 \
    --hard-char-dirs 3d_inverse_all_hard_char_seed20  3d_inverse_all_hard_char_seed30 \
    --soft-dirs      3d_inverse_all_soft_seed20       3d_inverse_all_soft_seed30 \
    --output CASE8_inverse_comparison_SN6_3x4.pdf
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import RegularGridInterpolator

# 三模式统一样式（与全套脚本一致，灰度打印可辨）
STYLE = {
    'ie':   dict(color='#1f77b4', ls='-',  marker='o', label='Hard-IE'),
    'char': dict(color='#2ca02c', ls='--', marker='^', label='Hard-CHAR'),
    'soft': dict(color='#d62728', ls=':',  marker='s', label='Soft'),
}
METHOD_ORDER = ['ie', 'char', 'soft']


# ============================================================
# 数据加载
# ============================================================
def _load_reference_sn_fd(ref_npz):
    """sn3d_sN_fd_solver 输出：phi(nx,ny,nz) + k_eff (+ mesh / 坐标)。"""
    phi_ref = np.asarray(ref_npz['phi'], dtype=float)     # (nx,ny,nz), 'ij'
    nx, ny, nz = phi_ref.shape
    files = set(ref_npz.files)
    if 'x' in files:
        x, y, z = ref_npz['x'], ref_npz['y'], ref_npz['z']
    else:
        xe = float(ref_npz['x_end']) if 'x_end' in files else 1.0
        ye = float(ref_npz['y_end']) if 'y_end' in files else 1.0
        ze = float(ref_npz['z_end']) if 'z_end' in files else 1.0
        x = (np.arange(nx) + 0.5) * xe / nx   # FD 网格为单元中心
        y = (np.arange(ny) + 0.5) * ye / ny
        z = (np.arange(nz) + 0.5) * ze / nz
    keff_ref = float(ref_npz['k_eff'])
    return x, y, z, phi_ref, keff_ref


def load_reference(ref_path, ref_order='openmc'):
    """加载参考解（自动识别 SN-FD / OpenMC 格式）。

    返回 x, y, z, phi_ref(均值归一), keff_ref。
    """
    ref_npz = np.load(ref_path)
    files = set(ref_npz.files)

    if 'k_eff' in files and 'phi' in files and 'scalar_flux' not in files:
        x, y, z, phi_ref, keff_ref = _load_reference_sn_fd(ref_npz)
        print(f'[REF] SN-FD reference: {os.path.basename(ref_path)}, '
              f'grid={phi_ref.shape}, k_eff={keff_ref:.6f}')
    else:
        phi_ref = ref_npz['scalar_flux'] if 'scalar_flux' in ref_npz \
            else ref_npz['phi']
        x, y, z = ref_npz['x'], ref_npz['y'], ref_npz['z']
        if phi_ref.ndim == 1:
            phi_ref = phi_ref.reshape(len(z), len(y), len(x)) \
                if ref_order == 'openmc' \
                else phi_ref.reshape(len(x), len(y), len(z))
        if ref_order == 'openmc':
            phi_ref = np.transpose(phi_ref, (2, 1, 0))
        keff_ref = float(ref_npz['keff']) if 'keff' in files \
            else float(ref_npz['k_eff']) if 'k_eff' in files else np.nan
        print(f'[REF] OpenMC reference: {os.path.basename(ref_path)}, '
              f'grid={phi_ref.shape}, k_eff={keff_ref:.6f}')

    phi_ref_norm = phi_ref / (np.mean(phi_ref) + 1e-30)
    return x, y, z, phi_ref_norm, keff_ref


def interpolate_to_ref(phi, xs, ys, zs, x_ref, y_ref, z_ref):
    if phi.shape == (len(x_ref), len(y_ref), len(z_ref)):
        return phi
    interp = RegularGridInterpolator((xs, ys, zs), phi,
                                     bounds_error=False, fill_value=0.0)
    X, Y, Z = np.meshgrid(x_ref, y_ref, z_ref, indexing='ij')
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    return interp(pts).reshape(len(x_ref), len(y_ref), len(z_ref))


def load_case(case_name, base_dir, x_ref, y_ref, z_ref):
    case_dir = case_name if os.path.isdir(case_name) else os.path.join(base_dir, case_name)
    out_path = os.path.join(case_dir, 'inverse_output.npz')
    if not os.path.exists(out_path):
        print(f'[WARN] {out_path} not found')
        return None
    out = np.load(out_path)
    phi = out['scalar_flux']
    phi_n = phi / (np.mean(phi) + 1e-30)
    phi_n = interpolate_to_ref(phi_n, out['x'], out['y'], out['z'],
                               x_ref, y_ref, z_ref)
    hist_path = os.path.join(case_dir, 'inverse_history.npz')
    history = None
    if os.path.exists(hist_path):
        hnpz = np.load(hist_path)
        history = {k: hnpz[k] for k in hnpz.files}

    data = {
        'case_dir': case_dir,
        'phi_norm': phi_n,
        'history': history,
        'nu_sigma_f_inferred': float(out['nu_sigma_f_inferred'])
                               if 'nu_sigma_f_inferred' in out else np.nan,
        'nu_sigma_f_true': float(out['nu_sigma_f_true'])
                           if 'nu_sigma_f_true' in out else np.nan,
    }
    print(f"[LOAD] {case_name}: nuSigma_f0={data['nu_sigma_f_inferred']:.6f} "
          f"(true={data['nu_sigma_f_true']:.6f})")
    return data


def load_group(dirs, base_dir, x_ref, y_ref, z_ref):
    g = [load_case(d, base_dir, x_ref, y_ref, z_ref) for d in dirs]
    return [d for d in g if d is not None]


# ============================================================
# 统计工具
# ============================================================
def average_history(data_list, key):
    """多种子历史曲线对齐求 mean±std（单种子时 std=0）。"""
    curves, epochs = [], None
    for d in data_list:
        h = d.get('history')
        if h is None or key not in h or 'epoch' not in h:
            continue
        c = np.asarray(h[key], dtype=float)
        if len(c) == 0:
            continue
        curves.append(c)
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


def diag_profile(phi, x, y, z, n=200):
    interp = RegularGridInterpolator((x, y, z), phi, bounds_error=False,
                                     fill_value=np.nan)
    t = np.linspace(0.0, 1.0, n)
    pts = np.stack([t * x.max(), t * y.max(), t * z.max()], axis=-1)
    return t, interp(pts)


def nearest_index(arr, value):
    return int(np.argmin(np.abs(np.asarray(arr) - value)))


def slice_xy(phi, iz):
    return phi[:, :, iz].T


# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='3x4 comparison for 3D inverse: Hard-IE / Hard-CHAR / Soft '
                    '(multi-seed mean±std, SN=6 FD reference).')
    parser.add_argument('--ref', type=str, default='sn3d_s6_result_100.npz',
                        help='SN=6 FD 参考解（sn3d_sN_fd_solver 输出），'
                             '也可用 OpenMC npz（自动识别格式）')
    parser.add_argument('--ref-order', type=str, default='openmc',
                        choices=['openmc', 'xyz'],
                        help='仅对 OpenMC npz 有效；SN-FD 格式自动识别')
    parser.add_argument('--ref-tag', type=str, default='Reference',
                        help='图内参考解标注')
    parser.add_argument('--base-dir', type=str, default='case3d_inverse_results')
    parser.add_argument('--hard-ie-dirs',   type=str, nargs='+', required=True)
    parser.add_argument('--hard-char-dirs', type=str, nargs='+', required=True)
    parser.add_argument('--soft-dirs',      type=str, nargs='+', required=True)
    parser.add_argument('--true-nu-sigma-f0', type=float, default=None,
                        help='真实 nu_sigma_f[0]；缺省从 inverse_output.npz 读取')
    parser.add_argument('--vmax-err', type=float, default=0.5)
    parser.add_argument('--markevery', type=int, default=50)
    parser.add_argument('--output', type=str,
                        default='CASE8_inverse_comparison_SN6_3x4.pdf')
    args = parser.parse_args()

    x_ref, y_ref, z_ref, phi_ref, keff_ref = load_reference(
        args.ref, args.ref_order)
    groups = {}
    for key, dirs in [('ie', args.hard_ie_dirs),
                      ('char', args.hard_char_dirs),
                      ('soft', args.soft_dirs)]:
        dl = load_group(dirs, args.base_dir, x_ref, y_ref, z_ref)
        if dl:
            groups[key] = dl
            print(f'[GROUP] {STYLE[key]["label"]}: {len(dl)} seed(s) loaded')
    if not groups:
        raise RuntimeError('No valid cases loaded.')

    all_data = [d for v in groups.values() for d in v]
    true_nu = args.true_nu_sigma_f0
    if true_nu is None:
        for d in all_data:
            if np.isfinite(d['nu_sigma_f_true']):
                true_nu = d['nu_sigma_f_true']
                break
        else:
            true_nu = 0.8

    print(f'\n[SUMMARY] true nu_sigma_f0 = {true_nu:.6f}, '
          f'{args.ref_tag} k_eff = {keff_ref:.6f}')

    extent = [x_ref.min(), x_ref.max(), y_ref.min(), y_ref.max()]
    iz = nearest_index(z_ref, 0.5 * (z_ref.min() + z_ref.max()))
    phi_avg = {k: average_flux(v) for k, v in groups.items()}
    vmax_phi = max([np.max(phi_ref)] + [np.max(p) for p in phi_avg.values()]) * 1.05
    TTT = args.markevery

    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(3, 4, figure=fig, hspace=0.32, wspace=0.30)

    # ================= 第一行：反演收敛诊断 =================
    # (a) nu_sigma_f[0] 反演收敛
    ax = fig.add_subplot(gs[0, 0])
    for key, dl in groups.items():
        ep, mean_c, std_c = average_history(dl, 'nu_sigma_f_0')
        if ep is not None:
            st = STYLE[key]
            ax.plot(ep[::TTT], mean_c[::TTT], color=st['color'], ls=st['ls'],
                    marker=st['marker'], ms=3.5, lw=1.8, label=st['label'])
            ax.fill_between(ep, mean_c - std_c, mean_c + std_c,
                            color=st['color'], alpha=0.15, linewidth=0)
    ax.axhline(true_nu, color='k', ls='--', lw=1.5,
               label=rf'True $\nu\Sigma_{{f,0}}$={true_nu:.3f}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'Inferred $\nu\Sigma_{f,0}$')
    ax.set_title('(a)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

    # (b) 参数相对误差
    ax = fig.add_subplot(gs[0, 1])
    for key, dl in groups.items():
        ep, mean_c, _ = average_history(dl, 'nu_sigma_f_0')
        if ep is not None:
            st = STYLE[key]
            err = np.abs(mean_c - true_nu) / (abs(true_nu) + 1e-30)
            ax.semilogy(ep[::TTT], err[::TTT] + 1e-16, color=st['color'],
                        ls=st['ls'], marker=st['marker'], ms=3.5, lw=1.8,
                        label=st['label'])
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'Relative Error of $\nu\Sigma_{f,0}$')
    ax.set_title('(b)', fontsize=14)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

    # (c) PDE / Meas 损失
    ax = fig.add_subplot(gs[0, 2])
    for key, dl in groups.items():
        st = STYLE[key]
        ep, m_pde, _ = average_history(dl, 'loss_pde')
        if ep is not None:
            ax.semilogy(ep[::TTT], m_pde[::TTT] + 1e-16, color=st['color'],
                        ls='-', lw=1.8, label=f'{st["label"]} PDE')
        ep, m_meas, _ = average_history(dl, 'loss_meas')

        if ep is not None:
            ax.semilogy(ep[::TTT], m_meas[::TTT] + 1e-16, color=st['color'],
                        ls='--', lw=1.8, label=f'{st["label"]} Meas.')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('(c)', fontsize=14)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(frameon=False, fontsize=9, ncol=2)

    # (d) Rayleigh 商 k_eff 收敛（叠加 SN-S6 FD 参考线）
    ax = fig.add_subplot(gs[0, 3])
    for key, dl in groups.items():
        ep, mean_c, std_c = average_history(dl, 'k_rayleigh')
        if ep is not None:
            st = STYLE[key]
            ax.plot(ep[::TTT], mean_c[::TTT], color=st['color'], ls=st['ls'],
                    marker=st['marker'], ms=3.5, lw=1.8, label=st['label'])
            ax.fill_between(ep, mean_c - std_c, mean_c + std_c,
                            color=st['color'], alpha=0.15, linewidth=0)
    if np.isfinite(keff_ref):
        ax.axhline(keff_ref, color='k', ls='--', lw=1.5,
                   label=rf'{args.ref_tag} ')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'$k_{\mathrm{Rayleigh}}$')
    ax.set_title(r'(d)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

    # ================= 第二行：z=mid 切片通量 =================
    specs = [('ref', args.ref_tag, phi_ref)] + [
        (key, STYLE[key]['label'], phi_avg[key]) for key in METHOD_ORDER
        if key in phi_avg
    ]
    for col, (_, name, phi) in enumerate(specs):
        ax = fig.add_subplot(gs[1, col])
        im = ax.imshow(slice_xy(phi, iz), extent=extent, origin='lower',
                       cmap='viridis', vmin=0, vmax=vmax_phi)
        ax.set_title(f'({chr(101 + col)}) {name}' ,
                     fontsize=14)
        ax.set_xlabel(r'$x$ (cm)')
        ax.set_ylabel(r'$y$ (cm)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ================= 第三行：z=mid 切片误差 + 对角线 =================
    for col, key in enumerate(METHOD_ORDER):
        if key not in phi_avg:
            continue
        ax = fig.add_subplot(gs[2, col])
        err = np.abs(phi_avg[key] - phi_ref) / (np.abs(phi_ref) + 1e-30)
        im = ax.imshow(slice_xy(err, iz), extent=extent, origin='lower',
                       cmap='hot_r', vmin=0)
        ax.set_title(f'({chr(105 + col)}) {STYLE[key]["label"]}'
                     , fontsize=14)
        ax.set_xlabel(r'$x$ (cm)')
        ax.set_ylabel(r'$y$ (cm)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (l) 空间对角线剖面
    ax = fig.add_subplot(gs[2, 3])
    t_d, d_ref = diag_profile(phi_ref, x_ref, y_ref, z_ref)
    ax.plot(t_d, d_ref, color='k', ls='-.', lw=1.8, label='Reference')
    for key in METHOD_ORDER:
        if key in phi_avg:
            st = STYLE[key]
            _, d_p = diag_profile(phi_avg[key], x_ref, y_ref, z_ref)
            ax.plot(t_d, d_p, color=st['color'], ls=st['ls'], lw=1.4,
                    label=st['label'])
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(r'$\phi(t,t,t)$')
    ax.set_title('(l)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)


    plt.savefig(args.output, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)

    # ================= 统计汇总（多种子 mean±std）=================
    print('\n' + '=' * 92)
    print(f'SUMMARY (vs {args.ref_tag}): 反演参数 | 参数误差(%) | '
          f'通量RMSE(%) | 通量最大误差(%)')
    print('=' * 92)
    phi_ref_mean = np.mean(np.abs(phi_ref))
    summary_lines = []
    for key in METHOD_ORDER:
        if key not in groups:
            continue
        dl = groups[key]
        nu_l = [d['nu_sigma_f_inferred'] for d in dl
                if np.isfinite(d['nu_sigma_f_inferred'])]
        perr = [abs(n - true_nu) / abs(true_nu) * 100 for n in nu_l]
        rmse = [np.sqrt(np.mean((d['phi_norm'] - phi_ref) ** 2))
                / phi_ref_mean * 100 for d in dl]
        merr = [np.max(np.abs(d['phi_norm'] - phi_ref)) / phi_ref_mean * 100
                for d in dl]
        line = (f"{STYLE[key]['label']:<10} "
                f"nuSf0={np.mean(nu_l):.4f}±{np.std(nu_l):.4f}  "
                f"paramErr={np.mean(perr):.2f}±{np.std(perr):.2f}%  "
                f"RMSE={np.mean(rmse):.2f}±{np.std(rmse):.2f}%  "
                f"maxErr={np.mean(merr):.2f}±{np.std(merr):.2f}%")
        print(line)
        summary_lines.append(line)
    print('=' * 92)
    print(f'Figure saved to: {args.output}')

    # 汇总表同步落盘（供论文表格引用）
    table_path = os.path.splitext(args.output)[0] + '_summary.txt'
    with open(table_path, 'w') as f:
        f.write(f'# Reference: {args.ref} ({args.ref_tag}), '
                f'k_eff={keff_ref:.6f}, true nu_sigma_f0={true_nu:.6f}\n')
        f.write('\n'.join(summary_lines) + '\n')
    print(f'Summary saved to: {table_path}')


if __name__ == '__main__':
    main()