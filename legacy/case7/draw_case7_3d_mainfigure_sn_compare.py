#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
draw_case7_3d_mainfigure_sn_compare.py

3D PINN 正问题 SN=4 / SN=6 双组对比主图脚本（学术发表版，一次运行产出 2 幅 4x4 图）。

设计思路
--------
* Fig.1：SN=4 组 —— 以 SN=4 FD 解为基准，Soft / Hard-CHAR / Hard-IE 三方法对比；
* Fig.2：SN=6 组 —— 以 SN=6 FD 解为基准，版式与 Fig.1 完全一致，便于论文并排引用；
* 两图均采用多种子 mean±std（Soft 1 seed, CHAR/IE 各 2 seeds）；
* 运行结束在终端打印并另存一张 SN=4 vs SN=6 跨组汇总表
  （k_eff 偏差 / 通量 RMSE / 相对 L2 / 最大逐点相对误差），用于支撑结论。

本次修改
--------
1) 部分种子外迭代不足 --target-outer（默认 20，如在 17/18 次结束）时，
   原逻辑按最短曲线截断，丢弃数据。现改为：
   用该种子【最后一个外迭代】的值向后补齐到 target_outer，
   适用于 k_eff / leakage/production / flux RMSE 全部外迭代历史曲线，
   保证多种子 mean±std 曲线覆盖完整 20 次外迭代，图面美观。
2) 跨 SN 汇总表由仅报均值改为 mean±std（逐种子先各自计算指标再统计）。

单图 4x4 布局（与 2D / 旧版 3D 脚本风格统一）：
    第一行：收敛诊断
        (a) k_eff convergence        (b) k_eff absolute error
        (c) leakage/production ratio (d) flux RMSE vs outer
    第二行：z=mid 切片通量
        (e) SN-FD Reference  (f) Hard-IE   (g) Hard-CHAR  (h) Soft
    第三行：z=mid 切片相对误差 + 空间对角线剖面
        (i) IE rel.err (j) CHAR rel.err (k) Soft rel.err  (l) space diagonal
    第四行：一维中心线剖面 + 对角线相对误差
        (m) X centerline  (n) Y centerline  (o) Z centerline  (p) diagonal error

典型用法：
python draw_case7_3d_mainfigure_sn_compare.py \
    --base-dir case3d_results \
    --ref-s4 sn3d_s4_result_100.npz \
    --s4-ie-dirs   3d_s4_hard_ie_seed20 3d_s4_hard_ie_seed42 \
    --s4-char-dirs 3d_s4_hard_char_seed20 3d_s4_hard_char_seed42 \
    --s4-soft-dirs 3d_s4_soft_seed20 \
    --ref-s6 sn3d_s6_result_100.npz \
    --s6-ie-dirs   3d_s6_hard_ie_seed20 3d_s6_hard_ie_seed42 \
    --s6-char-dirs 3d_s6_hard_char_seed20 3d_s6_hard_char_seed42 \
    --s6-soft-dirs 3d_s6_soft_seed20 \
    --out-prefix CASE7_3D --target-outer 20
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import RegularGridInterpolator

from draw_case7_3d_comparison import (
    load_reference,
    load_case,
    average_curve,
    plot_mean_std,
    positive_for_log,
    average_flux,
    relative_error,
    plot_flux_panel,
    group_metrics,
)

# 三方法统一样式（灰度打印可辨；与 2D 脚本一致）
STYLE = {
    'ie':   dict(color='#1f77b4', ls='-',  marker='o', label='Hard-IE'),
    'char': dict(color='#2ca02c', ls='--', marker='^', label='Hard-CHAR'),
    'soft': dict(color='#d62728', ls=':',  marker='s', label='Soft'),
}
METHOD_ORDER = ['ie', 'char', 'soft']


def nearest_index(arr, value):
    return int(np.argmin(np.abs(np.asarray(arr) - value)))


# ----------------------------------------------------------------------
# 外迭代历史补齐：末值 padding 到 target_outer
# ----------------------------------------------------------------------
def _pad_1d(arr, n_target):
    """1-D 数组不足 n_target 时用末值补齐；超过则原样返回。"""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 1 or len(arr) >= n_target:
        return arr
    return np.concatenate([arr, np.full(n_target - len(arr), arr[-1])])


def _pad_iter_axis(arr, n_target):
    """迭代序号轴：按原有步长向后延续（通常为 +1）。"""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 1 or len(arr) >= n_target:
        return arr
    if len(arr) >= 2:
        step = np.median(np.diff(arr))
    else:
        step = 1.0
    ext = arr[-1] + step * np.arange(1, n_target - len(arr) + 1)
    return np.concatenate([arr, ext])


def pad_case_outer_history(d, n_target):
    """对 load_case 返回的单个案例字典，将其 outer 历史补齐到 n_target。
    只处理 1-D 数组；outer_iter 按步长延续，其余键末值补齐。"""
    outer = d.get('outer')
    if outer is None or n_target <= 0:
        return d
    for key in list(outer.keys()):
        val = outer[key]
        if not isinstance(val, (list, np.ndarray)):
            continue
        arr = np.asarray(val)
        if arr.ndim != 1:
            continue
        if key == 'outer_iter':
            outer[key] = _pad_iter_axis(arr, n_target)
        else:
            outer[key] = _pad_1d(arr, n_target)
    return d


def pad_curve_pair(iters, values, n_target):
    """(迭代轴, 数值) 成对补齐到 n_target。"""
    return _pad_iter_axis(iters, n_target), _pad_1d(values, n_target)


# ----------------------------------------------------------------------
# 诊断数据提取
# ----------------------------------------------------------------------
def leakage_production_ratio(data_list, n_target=20):
    """从 outer history 计算 leakage/production 多种子 mean±std。
    ★ 修改：不足 n_target 的曲线用末值补齐，而非按最短截断。"""
    ratios, iters = [], None
    for d in data_list:
        outer = d.get('outer')
        if outer is None:
            continue
        leak = outer.get('leakage')
        prod = outer.get('production')
        if leak is None or prod is None:
            continue
        r = np.asarray(leak, dtype=float) / (np.asarray(prod, dtype=float) + 1e-30)
        ii = np.asarray(outer['outer_iter'], dtype=float)
        ii, r = pad_curve_pair(ii, r, n_target)
        ratios.append(r)
        if iters is None:
            iters = ii
    if not ratios:
        return None, None, None
    m = max(len(r) for r in ratios)
    arr = np.array([_pad_1d(r, m) for r in ratios])
    std = arr.std(axis=0) if len(arr) > 1 else np.zeros_like(arr[0])
    return iters[:m], arr.mean(axis=0), std


def history_rmse_vs_outer(data_list, phi_ref, n_target=20):
    """扫描各 outer checkpoint 的 phi_old，计算与参考解的 RMSE（归一化后）。
    ★ 修改：不足 n_target 的曲线用末值补齐，而非按最短截断。"""
    all_rmse, all_iters = [], None
    for d in data_list:
        case_dir = d.get('case_dir')
        if case_dir is None or not os.path.isdir(case_dir):
            continue
        ckpts = [f for f in os.listdir(case_dir)
                 if f.endswith('.pt') and 'outer' in f]
        if not ckpts:
            continue

        def key_fn(fn):
            try:
                return int(fn.split('outer_')[-1].split('.')[0])
            except Exception:
                return 0
        ckpts.sort(key=key_fn)
        iters, rmses = [], []
        for fn in ckpts:
            try:
                ckpt = torch.load(os.path.join(case_dir, fn), map_location='cpu')
                phi_old = np.asarray(ckpt['phi_old'], dtype=float)
                args_d = ckpt.get('args', {})
                if isinstance(args_d, dict):
                    xe, ye, ze = (args_d.get(k, 1.0)
                                  for k in ('x_end', 'y_end', 'z_end'))
                else:
                    xe = ye = ze = 1.0
                nx, ny, nz = phi_old.shape
                phi_n = phi_old / (phi_old.mean() + 1e-30)
                if phi_n.shape != phi_ref.shape:
                    interp = RegularGridInterpolator(
                        (np.linspace(0, xe, nx), np.linspace(0, ye, ny),
                         np.linspace(0, ze, nz)),
                        phi_n, bounds_error=False, fill_value=0.0)
                    X, Y, Z = np.meshgrid(
                        np.linspace(0, xe, phi_ref.shape[0]),
                        np.linspace(0, ye, phi_ref.shape[1]),
                        np.linspace(0, ze, phi_ref.shape[2]), indexing='ij')
                    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
                    phi_n = interp(pts).reshape(phi_ref.shape)
                rmses.append(float(np.sqrt(np.mean((phi_n - phi_ref) ** 2))))
                iters.append(key_fn(fn))
            except Exception as e:
                print(f'[WARN] skip {fn}: {e}')
        if rmses:
            ii, rr = pad_curve_pair(np.array(iters, dtype=float),
                                    np.array(rmses, dtype=float), n_target)
            all_rmse.append(rr)
            if all_iters is None:
                all_iters = ii
    if not all_rmse:
        return None, None, None
    m = max(len(r) for r in all_rmse)
    arr = np.array([_pad_1d(r, m) for r in all_rmse])
    std = arr.std(axis=0) if len(arr) > 1 else np.zeros_like(arr[0])
    return all_iters[:m], arr.mean(axis=0), std


# ----------------------------------------------------------------------
# 第一行：收敛诊断
# ----------------------------------------------------------------------
def plot_convergence_panels(fig, gs, groups, keff_ref, phi_ref, ref_tag, n_target=20):
    # (a) k_eff convergence
    ax = fig.add_subplot(gs[0, 0])
    for key, dl in groups.items():
        xx, yy, ss = average_curve(dl, 'outer', 'k_eff', 'outer_iter')
        if xx is not None:
            plot_mean_std(ax, xx, yy, ss, STYLE[key]['color'],
                          STYLE[key]['marker'], STYLE[key]['label'])
    ax.axhline(keff_ref, color='k', linestyle='--', linewidth=1.4,
               label=rf'{ref_tag} {keff_ref:.5f}')
    ax.set_xlabel('Outer Iteration')
    ax.set_ylabel(r'$k_{\mathrm{eff}}$')
    ax.set_title(r'(a) ', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    # (b) k_eff absolute error
    ax = fig.add_subplot(gs[0, 1])
    for key, dl in groups.items():
        xx, yy, _ = average_curve(dl, 'outer', 'k_eff', 'outer_iter')
        if xx is not None:
            st = STYLE[key]
            ax.semilogy(xx, positive_for_log(np.abs(yy - keff_ref)),
                        color=st['color'], ls=st['ls'], marker=st['marker'],
                        markersize=2.8, linewidth=1.5, label=st['label'])
    ax.set_xlabel('Outer Iteration')
    ax.set_ylabel(r'$|k_{\mathrm{eff}}-k_{\mathrm{eff}}^{\mathrm{ref}}|$')
    ax.set_title(rf'(b)', fontsize=14)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    # (c) leakage / production ratio
    ax = fig.add_subplot(gs[0, 2])
    for key, dl in groups.items():
        xx, rr, ss = leakage_production_ratio(dl, n_target=n_target)
        if xx is not None:
            st = STYLE[key]
            ax.plot(xx, rr, color=st['color'], ls=st['ls'], marker=st['marker'],
                    markersize=2.8, linewidth=1.5, label=st['label'])
            ax.fill_between(xx, rr - ss, rr + ss, color=st['color'],
                            alpha=0.15, linewidth=0)
    ax.axhline(1.0, color='k', linestyle='--', linewidth=1.4, label='Balance')
    ax.set_xlabel('Outer Iteration')
    ax.set_ylabel('Leakage / Production')
    ax.set_title('(c)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    # (d) flux RMSE vs outer（checkpoint 扫描）
    ax = fig.add_subplot(gs[0, 3])
    for key, dl in groups.items():
        xx, rr, ss = history_rmse_vs_outer(dl, phi_ref, n_target=n_target)
        if xx is not None:
            st = STYLE[key]
            ax.semilogy(xx, positive_for_log(rr), color=st['color'], ls=st['ls'],
                        marker=st['marker'], markersize=2.8, linewidth=1.5,
                        label=st['label'])
            ax.fill_between(xx, positive_for_log(rr - ss),
                            positive_for_log(rr + ss),
                            color=st['color'], alpha=0.15, linewidth=0)
    ax.set_xlabel('Outer Iteration')
    ax.set_ylabel('Flux RMSE')
    ax.set_title('(d) ', fontsize=14)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(frameon=False, fontsize=8)


# ----------------------------------------------------------------------
# 第二行：z=mid 切片通量（Ref / IE / CHAR / Soft）
# ----------------------------------------------------------------------
def plot_flux_row(fig, gs, phi_ref, phi_avg, x, y, z, ref_tag):
    iz = nearest_index(z, 0.5 * (z.min() + z.max()))
    vmax_flux = max(float(np.max(phi_ref)) * 1.05, 1e-12)
    plane_name = rf'$z={z[iz]:.3f}$ cm'

    specs = [('ref', ref_tag, phi_ref)] + [
        (key, STYLE[key]['label'], phi_avg[key]) for key in METHOD_ORDER
        if key in phi_avg
    ]
    for col, (_, name, phi) in enumerate(specs):
        ax = fig.add_subplot(gs[1, col])
        im = plot_flux_panel(ax, phi, 'xy', iz, x, y, z,
                             f'({chr(101 + col)}) {name}',
                             cmap='viridis', vmin=0, vmax=vmax_flux)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return iz


# ----------------------------------------------------------------------
# 第三行：z=mid 切片误差 + 空间对角线剖面
# ----------------------------------------------------------------------
def diag_profile(phi, x, y, z, n=200):
    interp = RegularGridInterpolator((x, y, z), phi, bounds_error=False,
                                     fill_value=np.nan)
    t = np.linspace(0.0, 1.0, n)
    pts = np.stack([t * x.max(), t * y.max(), t * z.max()], axis=-1)
    return t, interp(pts)


def plot_error_row(fig, gs, phi_ref, phi_avg, x, y, z, iz, vmax_err):
    plane_name = rf'$z={z[iz]:.3f}$ cm'
    for col, key in enumerate(METHOD_ORDER):
        if key not in phi_avg:
            continue
        ax = fig.add_subplot(gs[2, col])
        err = relative_error(phi_avg[key], phi_ref)
        im = plot_flux_panel(
            ax, err, 'xy', iz, x, y, z,
            f'({chr(105 + col)}) {STYLE[key]["label"]} ',
            cmap='hot_r', vmin=0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (l) 空间对角线剖面
    ax = fig.add_subplot(gs[2, 3])
    t_d, d_ref = diag_profile(phi_ref, x, y, z)
    ax.plot(t_d, d_ref, color='k', ls='-.', lw=1.8, label='Reference')
    for key in METHOD_ORDER:
        if key in phi_avg:
            st = STYLE[key]
            _, d_p = diag_profile(phi_avg[key], x, y, z)
            ax.plot(t_d, d_p, color=st['color'], ls=st['ls'], lw=1.4,
                    label=st['label'])
    ax.set_xlabel(r'Space Diagonal $t$')
    ax.set_ylabel(r'$\phi(t,t,t)$')
    ax.set_title('(l)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)


# ----------------------------------------------------------------------
# 第四行：X/Y/Z 中心线 + 对角线误差
# ----------------------------------------------------------------------
def plot_profile_row(fig, gs, phi_ref, phi_avg, x, y, z):
    ix = nearest_index(x, 0.5 * (x.min() + x.max()))
    iy = nearest_index(y, 0.5 * (y.min() + y.max()))
    iz = nearest_index(z, 0.5 * (z.min() + z.max()))

    centerlines = [
        (x, lambda p: p[:, iy, iz], '(m)', r'$x$ (cm)'),
        (y, lambda p: p[ix, :, iz], '(n)', r'$y$ (cm)'),
        (z, lambda p: p[ix, iy, :], '(o)', r'$z$ (cm)'),
    ]
    for col, (coord, get, title, xlabel) in enumerate(centerlines):
        ax = fig.add_subplot(gs[3, col])
        ax.plot(coord, get(phi_ref), 'k-', linewidth=1.7, label='Reference')
        for key in METHOD_ORDER:
            if key in phi_avg:
                st = STYLE[key]
                ax.plot(coord, get(phi_avg[key]), color=st['color'], ls=st['ls'],
                        marker=st['marker'], markersize=2.0, linewidth=1.4,
                        label=st['label'])
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r'$\phi$')
        ax.grid(True, alpha=0.3)
        if col == 0:
            ax.legend(frameon=False, fontsize=8, loc='best')

    # (p) 对角线相对误差
    ax = fig.add_subplot(gs[3, 3])
    t_d, d_ref = diag_profile(phi_ref, x, y, z)
    for key in METHOD_ORDER:
        if key in phi_avg:
            st = STYLE[key]
            _, d_p = diag_profile(phi_avg[key], x, y, z)
            err_d = np.abs(d_p - d_ref) / (np.abs(d_ref) + 1e-12)
            ax.plot(t_d, err_d, color=st['color'], ls=st['ls'], lw=1.4,
                    label=st['label'])
    ax.set_xlabel(r'Space Diagonal $t$')
    ax.set_ylabel('Relative error')
    ax.set_title('(p) ', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)


# ----------------------------------------------------------------------
# 逐种子指标 -> mean±std
# ----------------------------------------------------------------------
METRIC_KEYS = ['keff_mean', 'dk_pcm', 'rmse', 'rel_l2', 'max_rel_err']
# ★ 新增：k_eff 绝对误差 |k - k_ref| 与误差百分比 |k - k_ref|/k_ref×100%
EXTRA_KEYS = ['keff_abs_err', 'keff_err_pct']


def per_seed_metrics(data_list, phi_ref, keff_ref):
    """对组内每个种子单独计算指标（用该种子自身的通量），返回 dict of lists。"""
    per = {k: [] for k in METRIC_KEYS + EXTRA_KEYS}
    n = 0
    for d in data_list:
        phi_i = average_flux([d])
        m = group_metrics([d], phi_i, phi_ref, keff_ref)
        if m is None:
            continue
        n += 1
        for k in METRIC_KEYS:
            per[k].append(float(m[k]))
        k_i = float(m['keff_mean'])
        per['keff_abs_err'].append(abs(k_i - keff_ref))
        per['keff_err_pct'].append(abs(k_i - keff_ref) / abs(keff_ref) * 100.0)
    stats = {'n_seeds': n}
    for k in METRIC_KEYS + EXTRA_KEYS:
        v = np.array(per[k], dtype=float)
        stats[k] = v.mean() if len(v) else np.nan
        stats[k + '_std'] = v.std() if len(v) else np.nan
    return stats


# ----------------------------------------------------------------------
# 单组（一个 SN 水平）完整流程：加载 -> 画 4x4 -> 返回汇总指标
# ----------------------------------------------------------------------
def run_one_sn(sn_tag, ref_path, dir_groups, base_dir, vmax_err, output,
               n_target=20):
    """sn_tag 如 'SN-S4 (FD)'；dir_groups = {'ie': [...], 'char': [...], 'soft': [...]}"""
    print('\n' + '#' * 78)
    print(f'# {sn_tag}: loading reference and cases')
    print('#' * 78)
    x, y, z, phi_ref, keff_ref, ref_raw_mean = load_reference(ref_path)

    groups = {}
    for key in METHOD_ORDER:
        dl = [load_case(d, base_dir, x, y, z, ref_raw_mean)
              for d in dir_groups.get(key, [])]
        dl = [d for d in dl if d is not None]
        # ★ 修改：加载后立即补齐外迭代历史到 n_target
        dl = [pad_case_outer_history(d, n_target) for d in dl]
        if dl:
            groups[key] = dl
            print(f'[GROUP] {sn_tag} {STYLE[key]["label"]}: '
                  f'{len(dl)} seed(s) loaded')
    if not groups:
        print(f'[WARN] {sn_tag}: no valid cases loaded, figure skipped.')
        return None

    phi_avg = {k: average_flux(v) for k, v in groups.items()}

    fig = plt.figure(figsize=(18, 16))
    gs = GridSpec(4, 4, figure=fig, hspace=0.36, wspace=0.32)

    ref_tag = sn_tag  # 图内标注
    plot_convergence_panels(fig, gs, groups, keff_ref, phi_ref, ref_tag,
                            n_target=n_target)
    iz = plot_flux_row(fig, gs, phi_ref, phi_avg, x, y, z, ref_tag)
    plot_error_row(fig, gs, phi_ref, phi_avg, x, y, z, iz, vmax_err)
    plot_profile_row(fig, gs, phi_ref, phi_avg, x, y, z)



    plt.savefig(output, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f'[SAVE] {sn_tag} 4x4 figure saved to: {output}')

    # ★ 修改：逐种子指标 -> mean±std（保留原 group_metrics 均值结果以兼容）
    metrics = {k: group_metrics(v, phi_avg[k], phi_ref, keff_ref)
               for k, v in groups.items()}
    stats = {k: per_seed_metrics(v, phi_ref, keff_ref)
             for k, v in groups.items()}
    return {'keff_ref': keff_ref, 'metrics': metrics, 'stats': stats}


# ----------------------------------------------------------------------
# 跨 SN 汇总表（终端打印 + 落盘 txt）— mean±std 版
# ----------------------------------------------------------------------
def _ms(mean, std, fmt):
    """mean±std 格式化；单种子时 std=0 也照常打印。"""
    if np.isnan(mean):
        return 'N/A'
    return f'{mean:{fmt}}±{std:{fmt}}'


def format_summary_table(results):
    """results: {sn_tag: run_one_sn 返回值}"""
    lines = []
    sep = '=' * 130
    lines.append(sep)
    lines.append('CROSS-SN SUMMARY (per-seed mean±std; errors vs corresponding SN-FD reference)')
    lines.append(sep)
    header = (f'{"Group":<12}{"Method":<11}{"seeds":>5}{"k_eff_ref":>11}'
              f'{"k_eff(mean±std)":>24}{"|dk|(mean±std)":>20}'
              f'{"|dk|%(mean±std)":>20}'
              f'{"RMSE(mean±std)":>22}{"RelL2(mean±std)":>22}'
              f'{"MaxRelErr(mean±std)":>22}')
    lines.append(header)
    lines.append('-' * 130)
    for sn_tag, res in results.items():
        if res is None:
            continue
        keff_ref = res['keff_ref']
        for key in METHOD_ORDER:
            s = res.get('stats', {}).get(key)
            if s is None or s['n_seeds'] == 0:
                continue
            lines.append(
                f'{sn_tag:<12}{STYLE[key]["label"]:<11}{s["n_seeds"]:>5}'
                f'{keff_ref:>11.6f}'
                f'{_ms(s["keff_mean"]*1e5, s["keff_mean_std"]*1e5, ".2f"):>24}'
                f'{_ms(s["keff_abs_err"]*1e5, s["keff_abs_err_std"]*1e5, ".2f"):>20}'
                #f'{_ms(s["keff_err_pct"], s["keff_err_pct_std"], ".2f"):>20}'
                f'{_ms(s["rmse"]*100, s["rmse_std"]*100, ".2f"):>22}'
                f'{_ms(s["rel_l2"]*100, s["rel_l2_std"]*100, ".2f"):>22}'
                f'{_ms(s["max_rel_err"]*100, s["max_rel_err_std"]*100, ".2f"):>22}')
        lines.append('-' * 130)
    # 若两组都成功，附加 S4 vs S6 参考解本身的差异
    tags = [t for t, r in results.items() if r is not None]
    if len(tags) == 2:
        k1, k2 = (results[t]['keff_ref'] for t in tags)
        lines.append(f'Reference k_eff difference ({tags[1]} - {tags[0]}): '
                     f'|dk|={abs(k2 - k1):.2e} '
                     f'({abs(k2 - k1) / abs(k1) * 100.0:.2f}%), '
                     f'{k2:.6f} vs {k1:.6f}')
    lines.append(sep)
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(
        description='Two 4x4 main figures: SN=4 & SN=6, Hard-IE vs Hard-CHAR vs Soft (3D forward).')
    p.add_argument('--base-dir', type=str, default='case3d_results')
    p.add_argument('--vmax-err', type=float, default=0.5)
    p.add_argument('--out-prefix', type=str, default='CASE7_3D')
    p.add_argument('--target-outer', type=int, default=20,
                   help='外迭代历史补齐目标长度：不足该值的种子用末值补齐（默认 20）')

    # ---- SN=4 组 ----
    p.add_argument('--ref-s4', type=str, default=None,
                   help='SN=4 FD 参考解 npz（不提供则跳过 SN=4 图）')
    p.add_argument('--s4-ie-dirs',   type=str, nargs='+', default=[])
    p.add_argument('--s4-char-dirs', type=str, nargs='+', default=[])
    p.add_argument('--s4-soft-dirs', type=str, nargs='+', default=[])

    # ---- SN=6 组 ----
    p.add_argument('--ref-s6', type=str, default=None,
                   help='SN=6 FD 参考解 npz（不提供则跳过 SN=6 图）')
    p.add_argument('--s6-ie-dirs',   type=str, nargs='+', default=[])
    p.add_argument('--s6-char-dirs', type=str, nargs='+', default=[])
    p.add_argument('--s6-soft-dirs', type=str, nargs='+', default=[])

    args = p.parse_args()
    if args.ref_s4 is None and args.ref_s6 is None:
        raise SystemExit('At least one of --ref-s4 / --ref-s6 must be given.')

    results = {}
    if args.ref_s4 is not None:
        results['SN-S4 (FD)'] = run_one_sn(
            'Reference', args.ref_s4,
            {'ie': args.s4_ie_dirs, 'char': args.s4_char_dirs,
             'soft': args.s4_soft_dirs},
            args.base_dir, args.vmax_err,
            f'{args.out_prefix}_SN4_mainfigure_4x4.pdf',
            n_target=args.target_outer)
    if args.ref_s6 is not None:
        results['SN-S6 (FD)'] = run_one_sn(
            'Reference', args.ref_s6,
            {'ie': args.s6_ie_dirs, 'char': args.s6_char_dirs,
             'soft': args.s6_soft_dirs},
            args.base_dir, args.vmax_err,
            f'{args.out_prefix}_SN6_mainfigure_4x4.pdf',
            n_target=args.target_outer)

    table = format_summary_table(results)
    print('\n' + table + '\n')
    table_path = f'{args.out_prefix}_cross_sn_summary.txt'
    with open(table_path, 'w') as f:
        f.write(table + '\n')
    print(f'[SAVE] Cross-SN summary table saved to: {table_path}')


if __name__ == '__main__':
    main()