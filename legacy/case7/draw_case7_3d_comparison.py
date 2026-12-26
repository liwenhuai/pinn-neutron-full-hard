#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
draw_case7_3d_comparison.py

3D 八区域 PINN 结果加载与绘图工具模块（SN=4 / SN=6 双参考解版）。

供 draw_case7_3d_mainfigure_sn_compare.py 等主图脚本 import 使用，提供：
    load_reference   加载参考解（自动识别 OpenMC npz 或 sn3d_sN_fd_solver npz）
    load_case        加载单个训练算例（checkpoint phi_old + outer/inner 历史）
    average_curve    多种子历史曲线对齐求 mean±std
    plot_mean_std    带阴影的均值曲线
    positive_for_log semilogy 前的正数截断
    average_flux     多种子平均通量
    relative_error   逐点相对误差
    plot_flux_panel  绘制某一坐标平面的中心切片
    group_metrics    单方法组（多种子平均后）的 k_eff/RMSE/RelL2 汇总

数据约定：
    OpenMC 参考 npz: x, y, z, scalar_flux(或 phi), keff   (ref_order='openmc' 时转置)
    SN-FD 参考 npz:  phi(nx,ny,nz), k_eff, mesh [+ x,y,z 或 x_end/y_end/z_end]
                     —— sn3d_sN_fd_solver.py 的输出，(nx,ny,nz) 'ij' 索引，不转置
    算例目录 {base_dir}/{case_name}/:
        ckpt_outer_*.pt   含 'phi_old'(nx,ny,nz 未归一化), 'args', 'k_eff'
        outer_history.npz 含 outer_iter, k_eff, delta_phi, phi_mean_raw,
                             production, absorption, leakage 等
        inner_history.npz 含 epoch, loss_pde, ...
"""

import os
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator


# ============================================================
# 参考解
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
        x = (np.arange(nx) + 0.5) * xe / nx
        y = (np.arange(ny) + 0.5) * ye / ny
        z = (np.arange(nz) + 0.5) * ze / nz
    keff_ref = float(ref_npz['k_eff'])
    return x, y, z, phi_ref, keff_ref


def load_reference(ref_path, ref_order='openmc'):
    """加载参考解（自动识别格式）。

    - sn3d_sN_fd_solver 输出（含 'k_eff' 与 'phi'、无 'scalar_flux'）：
      直接按 (nx,ny,nz) 读取，不转置；
    - OpenMC npz：ref_order='openmc' 按 (nz,ny,nx) 存储并转置；'xyz' 不转置。

    返回 x, y, z, phi_ref(均值归一), keff_ref, ref_raw_mean(原始均值，供 PINN 对齐)。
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
        # 一维展平存储时按网格尺寸恢复三维
        if phi_ref.ndim == 1:
            phi_ref = phi_ref.reshape(len(z), len(y), len(x)) \
                if ref_order == 'openmc' \
                else phi_ref.reshape(len(x), len(y), len(z))
        if ref_order == 'openmc':
            phi_ref = np.transpose(phi_ref, (2, 1, 0))
        keff_ref = float(ref_npz['keff']) if 'keff' in ref_npz else np.nan
        print(f'[REF] OpenMC reference: {os.path.basename(ref_path)}, '
              f'grid={phi_ref.shape}, k_eff={keff_ref:.6f}')

    ref_raw_mean = float(np.mean(phi_ref))
    phi_ref_norm = phi_ref / (ref_raw_mean + 1e-30)
    return x, y, z, phi_ref_norm, keff_ref, ref_raw_mean


# ============================================================
# 算例加载
# ============================================================
def _find_ckpt(case_dir):
    """取 outer 序号最大的 checkpoint。"""
    ckpts = [f for f in os.listdir(case_dir)
             if f.endswith('.pt') and 'outer' in f]
    if not ckpts:
        return None

    def key_fn(fn):
        try:
            return int(fn.split('outer_')[-1].split('.')[0])
        except Exception:
            return -1
    ckpts.sort(key=key_fn)
    return os.path.join(case_dir, ckpts[-1])


def _find_history(case_dir, tag):
    for f in os.listdir(case_dir):
        if tag in f and f.endswith('.npz'):
            npz = np.load(os.path.join(case_dir, f))
            return {k: npz[k] for k in npz.files}
    return None


def load_case(case_name, base_dir, x_ref, y_ref, z_ref, ref_raw_mean):
    """加载单个算例。

    返回 dict:
        'case_dir', 'phi'(插值到参考网格、mean=1 归一),
        'keff', 'outer'(outer history dict), 'inner'(inner history dict)
    失败返回 None。
    """
    case_dir = case_name if os.path.isdir(case_name) \
        else os.path.join(base_dir, case_name)
    if not os.path.isdir(case_dir):
        print(f'[WARN] case dir not found: {case_dir}')
        return None

    ckpt_path = _find_ckpt(case_dir)
    if ckpt_path is None:
        print(f'[WARN] no outer checkpoint in: {case_dir}')
        return None

    try:
        ckpt = torch.load(ckpt_path, map_location='cpu')
    except Exception as e:
        print(f'[WARN] failed to load {ckpt_path}: {e}')
        return None

    phi_old = np.asarray(ckpt['phi_old'], dtype=float)          # (nx,ny,nz) 未归一化
    ckpt_args = ckpt.get('args', {})
    if isinstance(ckpt_args, dict):
        xe = ckpt_args.get('x_end', 1.0)
        ye = ckpt_args.get('y_end', 1.0)
        ze = ckpt_args.get('z_end', 1.0)
    else:
        xe = ye = ze = 1.0

    # 统一为 mean=1（与 load_reference 输出一致）
    phi_n = phi_old / (np.mean(phi_old) + 1e-30)

    # 插值到参考网格（三线性）
    if phi_n.shape != (len(x_ref), len(y_ref), len(z_ref)):
        nx, ny, nz = phi_n.shape
        interp = RegularGridInterpolator(
            (np.linspace(0, xe, nx), np.linspace(0, ye, ny),
             np.linspace(0, ze, nz)),
            phi_n, bounds_error=False, fill_value=0.0)
        X, Y, Z = np.meshgrid(x_ref, y_ref, z_ref, indexing='ij')
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        phi_n = interp(pts).reshape(len(x_ref), len(y_ref), len(z_ref))

    keff = ckpt.get('k_eff', np.nan)
    if isinstance(keff, torch.Tensor):
        keff = keff.item()
    keff = float(keff)

    data = {
        'case_dir': case_dir,
        'phi': phi_n,
        'keff': keff,
        'outer': _find_history(case_dir, 'outer_history'),
        'inner': _find_history(case_dir, 'inner_history'),
    }
    print(f'[LOAD] {case_name}: k_eff={keff:.5f}, ckpt={os.path.basename(ckpt_path)}')
    return data


# ============================================================
# 曲线统计
# ============================================================
def average_curve(data_list, group, key, xkey):
    """多种子历史曲线对齐求 mean±std。

    group: 'outer' 或 'inner'；返回 (x, mean, std)，无数据返回 (None, None, None)。
    单种子时 std=0（Soft 组只有一个随机种子）。
    """
    xs, ys = None, []
    for d in data_list:
        hist = d.get(group)
        if hist is None or key not in hist or xkey not in hist:
            continue
        y = np.asarray(hist[key], dtype=float)
        if len(y) == 0:
            continue
        ys.append(y)
        if xs is None:
            xs = np.asarray(hist[xkey], dtype=float)
    if not ys:
        return None, None, None
    m = min(len(y) for y in ys)
    arr = np.array([y[:m] for y in ys])
    std = arr.std(axis=0) if len(arr) > 1 else np.zeros_like(arr[0])
    return xs[:m], arr.mean(axis=0), std


def plot_mean_std(ax, x, y, s, color, marker, label, markevery=1):
    """带 ±std 阴影的均值曲线。"""
    sl = slice(None, None, markevery)
    ax.plot(x[sl], y[sl], color=color, marker=marker, markersize=3.5,
            linewidth=1.8, label=label)
    ax.fill_between(x, y - s, y + s, color=color, alpha=0.15, linewidth=0)


def positive_for_log(arr, floor=1e-16):
    """semilogy 前的正数截断。"""
    return np.maximum(np.asarray(arr, dtype=float), floor)


# ============================================================
# 通量统计与切片绘图
# ============================================================
def average_flux(data_list):
    """多种子平均通量（各 seed 已插值到同一参考网格）。"""
    return np.mean([d['phi'] for d in data_list], axis=0)


def relative_error(phi_pred, phi_ref):
    return np.abs(phi_pred - phi_ref) / (np.abs(phi_ref) + 1e-30)


def _slice_plane(phi, plane, index):
    """按坐标平面切片并转为 imshow 习惯的方向（行=第二轴）。"""
    if plane == 'xy':   # 固定 z，展示 x-y
        return phi[:, :, index].T
    if plane == 'xz':   # 固定 y，展示 x-z
        return phi[:, index, :].T
    if plane == 'yz':   # 固定 x，展示 y-z
        return phi[index, :, :].T
    raise ValueError(f'unknown plane: {plane}')


def plot_flux_panel(ax, phi, plane, index, x, y, z, title,
                    cmap='viridis', vmin=None, vmax=None):
    """绘制某一坐标平面的切片，返回 imshow 句柄。"""
    img = _slice_plane(phi, plane, index)
    if plane == 'xy':
        extent = [x.min(), x.max(), y.min(), y.max()]
        xlabel, ylabel = r'$x$ (cm)', r'$y$ (cm)'
    elif plane == 'xz':
        extent = [x.min(), x.max(), z.min(), z.max()]
        xlabel, ylabel = r'$x$ (cm)', r'$z$ (cm)'
    else:
        extent = [y.min(), y.max(), z.min(), z.max()]
        xlabel, ylabel = r'$y$ (cm)', r'$z$ (cm)'
    im = ax.imshow(img, extent=extent, origin='lower',
                   cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return im


# ============================================================
# 组级汇总指标（供跨 SN 对比表使用）
# ============================================================
def group_metrics(data_list, phi_avg, phi_ref, keff_ref):
    """单方法组汇总：k_eff 均值±std、通量 RMSE、相对 L2、最大逐点相对误差。

    返回 dict（可直接打印或写入汇总表）。
    """
    keffs = np.array([d['keff'] for d in data_list], dtype=float)
    rmse = float(np.sqrt(np.mean((phi_avg - phi_ref) ** 2)))
    rel_l2 = float(np.linalg.norm(phi_avg - phi_ref)
                   / (np.linalg.norm(phi_ref) + 1e-30))
    max_rel = float(np.max(relative_error(phi_avg, phi_ref)))
    return {
        'n_seeds': len(data_list),
        'keff_mean': float(np.nanmean(keffs)),
        'keff_std': float(np.nanstd(keffs)) if len(keffs) > 1 else 0.0,
        'dk_pcm': (float(np.nanmean(keffs)) - keff_ref) * 1e5,
        'rmse': rmse,
        'rel_l2': rel_l2,
        'max_rel_err': max_rel,
    }
