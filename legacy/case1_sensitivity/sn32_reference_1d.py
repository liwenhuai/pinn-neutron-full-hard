#!/usr/bin/env python3
"""
sn32_reference_1d.py — 一维平板固定源中子输运 SN(S32) 有限差分基准解

与 train_unified_1d_v2.py 求解的方程严格一致:
    mu * dpsi/dx + sigma_t * psi = (sigma_s/2) * phi + Q(x)/2,   x in [0,1]
    phi(x) = ∫_{-1}^{1} psi(x, mu) dmu  ≈ Σ_m w_m * psi(x, mu_m)
    Q(x)   = Q_x0 * (1-x) + Q_x1 * x           (各向同性外源, 除以2)
边界:
    'V' 真空: 入射角通量为 0
    'R' 反射: 入射角通量 = 对应出射方向角通量 (镜像)

离散格式:
    角度: S32 高斯-勒让德求积 (32个方向, 与 leggauss 一致)
    空间: 菱形差分 (Diamond Difference), 二阶精度
    迭代: 经典源迭代 (Source Iteration)

用法:
    python sn32_reference_1d.py
    python sn32_reference_1d.py --bc_x0 R --bc_x1 V --sigma_t 1.0 --sigma_s 0.7 \
        --Q_x0 1.0 --Q_x1 1.0 --n_cells 500 --out sn32_reference.npz

输出 npz 包含:
    x           : 网格点坐标 (n_cells+1 个点, 通量线性插值到边上)
    scalar_flux : 对应标量通量
    另含 x_centers / phi_centers (网格中心值) 和角通量 psi_centers
    可直接用于:  train_unified_1d_v2.py --reference sn32_reference.npz
"""

import argparse
import numpy as np
from numpy.polynomial.legendre import leggauss


def sn_diamond_solve(sn_order=32, n_cells=500,
                     sigma_t=1.0, sigma_s=0.7,
                     Q_x0=1.0, Q_x1=1.0,
                     bc_x0='V', bc_x1='V',
                     tol=1e-10, max_iter=2000):
    """SN 菱形差分源迭代求解, 返回网格中心角通量等结果."""

    # ── 角度: S_N 高斯-勒让德 ──
    mu, w = leggauss(sn_order)
    # 按 mu 从负到正排序 (leggauss 已升序)
    idx = np.argsort(mu)
    mu, w = mu[idx], w[idx]

    # ── 空间网格 ──
    L = 1.0
    dx = L / n_cells
    x_e = np.linspace(0.0, L, n_cells + 1)          # 网格边
    x_c = 0.5 * (x_e[:-1] + x_e[1:])                 # 网格中心

    Q = Q_x0 * (1.0 - x_c) + Q_x1 * x_c              # 中心处外源

    psi = np.zeros((sn_order, n_cells))              # 中心角通量
    phi = np.zeros(n_cells)

    # ── 源迭代 ──
    for it in range(max_iter):
        phi_old = phi.copy()
        S = (sigma_s / 2.0) * phi + Q / 2.0          # 各向同性总源(含散射)

        # 边界入射通量
        in_left = np.zeros(sn_order)                 # x=0 处, mu>0 入射
        in_right = np.zeros(sn_order)                # x=1 处, mu<0 入射
        if bc_x0 == 'R':
            # 反射: 入射(mu>0) = 上次迭代的出射(mu<0镜像), 先按0处理,
            # 反射边界用出射边通量回代(见下方扫描后更新)
            pass

        # ── 正向扫描 mu>0 (左 -> 右) ──
        pos = mu > 0
        mu_pos = mu[pos]
        w_pos = w[pos]
        psi_edge_left = np.zeros(len(mu_pos))        # x=0 入射
        if bc_x0 == 'R':
            # 反射边界: 入射 = 镜像出射边通量(用上一迭代值启动, 迭代内自洽)
            psi_edge_left = refl_right_to_left.copy() if it > 0 else np.zeros(len(mu_pos))

        psi_pos = np.zeros((len(mu_pos), n_cells))
        out_right_pos = np.zeros(len(mu_pos))
        for m in range(len(mu_pos)):
            mm = mu_pos[m]
            a = mm / dx + sigma_t / 2.0
            b = mm / dx - sigma_t / 2.0
            edge_in = psi_edge_left[m]
            for i in range(n_cells):
                edge_out = (S[i] + b * edge_in) / a   # 菱形差分: a=μ/dx+σt/2, b=μ/dx-σt/2
                psi_pos[m, i] = 0.5 * (edge_in + edge_out)
                edge_in = edge_out
            out_right_pos[m] = edge_in              # x=1 处出射边通量

        # ── 反向扫描 mu<0 (右 -> 左) ──
        neg = ~pos
        mu_neg = mu[neg]                              # 负值, 升序(最负在前)
        psi_edge_right = np.zeros(len(mu_neg))
        if bc_x1 == 'R':
            psi_edge_right = refl_left_to_right.copy() if it > 0 else np.zeros(len(mu_neg))

        psi_neg = np.zeros((len(mu_neg), n_cells))
        out_left_neg = np.zeros(len(mu_neg))
        for m in range(len(mu_neg)):
            mm = mu_neg[m]
            a = abs(mm) / dx + sigma_t / 2.0
            b = abs(mm) / dx - sigma_t / 2.0
            edge_in = psi_edge_right[m]
            for i in range(n_cells - 1, -1, -1):
                edge_out = (S[i] + b * edge_in) / a   # 右向扫描用 |μ|
                psi_neg[m, i] = 0.5 * (edge_in + edge_out)
                edge_in = edge_out
            out_left_neg[m] = edge_in               # x=0 处出射边通量

        # ── 反射边界回代 (镜像映射) ──
        # mu>0 方向数组与 |mu|<0 方向数组按 |mu| 一一对应(高斯点对称)
        # mu_pos 升序: |mu| 从小到大; mu_neg 升序(最负->接近0): |mu| 从大到小
        refl_right_to_left = out_left_neg[::-1].copy()   # x=0: 入射(mu>0) = 出射(mu<0)镜像
        refl_left_to_right = out_right_pos[::-1].copy()  # x=1: 入射(mu<0) = 出射(mu>0)镜像

        # ── 组装角通量并更新标量通量 ──
        psi[pos, :] = psi_pos
        psi[neg, :] = psi_neg
        phi = np.sum(w[:, None] * psi, axis=0)

        err = np.max(np.abs(phi - phi_old) / (np.abs(phi) + 1e-30))
        if err < tol:
            print(f"  源迭代收敛: iter={it+1}, err={err:.2e}")
            break
    else:
        print(f"  警告: 源迭代未收敛 (max_iter={max_iter}), 最终 err={err:.2e}")

    return x_e, x_c, phi, psi, mu, w


def main():
    p = argparse.ArgumentParser(description='S32 finite-difference reference (1D fixed source)')
    p.add_argument('--sn_order', type=int, default=32)
    p.add_argument('--n_cells', type=int, default=500,
                   help='空间网格数 (菱形差分二阶, 500格通常足够)')
    p.add_argument('--sigma_t', type=float, default=1.0)
    p.add_argument('--sigma_s', type=float, default=0.7)
    p.add_argument('--Q_x0', type=float, default=1.0)
    p.add_argument('--Q_x1', type=float, default=1.0)
    p.add_argument('--bc_x0', type=str, default='R', choices=['V', 'R'])
    p.add_argument('--bc_x1', type=str, default='V', choices=['V', 'R'])
    p.add_argument('--tol', type=float, default=1e-10)
    p.add_argument('--out', type=str, default='sn32_reference.npz')
    args = p.parse_args()

    print(f"S{args.sn_order} 菱形差分基准: σt={args.sigma_t}, σs={args.sigma_s}, "
          f"Q=({args.Q_x0},{args.Q_x1}), BC=({args.bc_x0},{args.bc_x1}), cells={args.n_cells}")

    x_e, x_c, phi_c, psi_c, mu, w = sn_diamond_solve(
        sn_order=args.sn_order, n_cells=args.n_cells,
        sigma_t=args.sigma_t, sigma_s=args.sigma_s,
        Q_x0=args.Q_x0, Q_x1=args.Q_x1,
        bc_x0=args.bc_x0, bc_x1=args.bc_x1, tol=args.tol)

    # 网格边通量(线性插值, 用于与PINN逐点对比)
    x_nodes = x_e
    phi_nodes = np.concatenate([[phi_c[0]], 0.5 * (phi_c[:-1] + phi_c[1:]), [phi_c[-1]]])

    # 守恒性诊断: dJ/dx + (σt-σs)φ = Q
    J = np.sum(w[:, None] * mu[:, None] * psi_c, axis=0)
    balance = np.abs(np.diff(J) / (x_c[1] - x_c[0])
                     + (args.sigma_t - args.sigma_s) * 0.5 * (phi_c[:-1] + phi_c[1:])
                     - (args.Q_x0 * (1 - 0.5 * (x_c[:-1] + x_c[1:]))
                        + args.Q_x1 * 0.5 * (x_c[:-1] + x_c[1:])))
    print(f"  守恒残差 max={balance.max():.2e}")
    print(f"  phi范围: [{phi_c.min():.4f}, {phi_c.max():.4f}]")

    np.savez(args.out,
             x=x_nodes, scalar_flux=phi_nodes,      # PINN --reference 读取的键
             x_centers=x_c, phi_centers=phi_c,
             mu=mu, w=w, psi_centers=psi_c)
    print(f"  已保存: {args.out} (含 x / scalar_flux, 可直接用于 --reference)")


if __name__ == '__main__':
    main()