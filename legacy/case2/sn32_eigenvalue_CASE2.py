#!/usr/bin/env python3
"""
sn32_eigenvalue_CASE2.py — 一维平板单群本征值问题 SN(S32) 有限差分基准解

与 train_eigenvalue_1d.py (CASE2) 求解的方程严格一致:
    mu * dpsi/dx + sigma_t * psi = (sigma_s * phi + nu_sigma_f * phi / k_eff) / 2,  x in [0,1]
    phi(x) = ∫ psi dmu ≈ Σ_m w_m psi(x, mu_m)
    默认参数: sigma_t=1.0, sigma_s=0.7, nu_sigma_f=0.8, 左反射(R)右真空(V)

离散格式:
    角度: S32 高斯-勒让德求积
    空间: 菱形差分 (Diamond Difference), 二阶精度
    迭代: 幂迭代 (Power Iteration), 内层为固定源源迭代(此处直接一次扫描即可,
          因为各向同性源完全由上一外迭代的 phi 给出)

用法:
    python sn32_eigenvalue_CASE2.py
    python sn32_eigenvalue_CASE2.py --n_cells 1000 --out sn32_CASE2_eigenvalue.npz

输出 npz 包含 train_eigenvalue_1d.py --reference 所需的键:
    x           : 网格点坐标
    scalar_flux : 标量通量 (已归一化到 mean=1, 训练脚本内部也会再归一化)
    keff        : k_eff 本征值
    另附 x_centers / phi_centers / psi_centers / mu / w 供进一步分析
"""

import argparse
import numpy as np
from numpy.polynomial.legendre import leggauss


def sn_sweep(S, mu, w, dx, n_cells, sigma_t, bc_x0, bc_x1,
             in_left=None, in_right=None):
    """给定各向同性源 S(网格中心), 做一次 SN 菱形差分空间扫描.
    返回中心角通量 psi (sn_order, n_cells) 与两端出射边通量."""
    pos = mu > 0
    mu_pos, mu_neg = mu[pos], mu[pos == False] if False else mu[~pos]
    n_pos, n_neg = len(mu_pos), len(mu_neg)

    psi_pos = np.zeros((n_pos, n_cells))
    out_right_pos = np.zeros(n_pos)
    edge_left = np.zeros(n_pos) if in_left is None else in_left.copy()
    for m in range(n_pos):
        a = mu_pos[m] / dx + sigma_t / 2.0
        b = mu_pos[m] / dx - sigma_t / 2.0
        edge_in = edge_left[m]
        for i in range(n_cells):
            edge_out = (S[i] + b * edge_in) / a
            psi_pos[m, i] = 0.5 * (edge_in + edge_out)
            edge_in = edge_out
        out_right_pos[m] = edge_in

    psi_neg = np.zeros((n_neg, n_cells))
    out_left_neg = np.zeros(n_neg)
    edge_right = np.zeros(n_neg) if in_right is None else in_right.copy()
    for m in range(n_neg):
        am = abs(mu_neg[m])
        a = am / dx + sigma_t / 2.0
        b = am / dx - sigma_t / 2.0
        edge_in = edge_right[m]
        for i in range(n_cells - 1, -1, -1):
            edge_out = (S[i] + b * edge_in) / a
            psi_neg[m, i] = 0.5 * (edge_in + edge_out)
            edge_in = edge_out
        out_left_neg[m] = edge_in

    psi = np.zeros((len(mu), n_cells))
    psi[pos, :] = psi_pos
    psi[~pos, :] = psi_neg
    return psi, out_left_neg, out_right_pos


def sn_eigenvalue_solve(sn_order=32, n_cells=500,
                        sigma_t=1.0, sigma_s=0.7, nu_sigma_f=0.8,
                        bc_x0='R', bc_x1='V',
                        tol_k=1e-9, tol_phi=1e-9, max_iter=5000):
    """幂迭代求解 k_eff 与本征通量."""

    mu, w = leggauss(sn_order)
    idx = np.argsort(mu)
    mu, w = mu[idx], w[idx]

    L = 1.0
    dx = L / n_cells
    x_e = np.linspace(0.0, L, n_cells + 1)
    x_c = 0.5 * (x_e[:-1] + x_e[1:])

    k_eff = 1.0
    phi = np.ones(n_cells)                       # 平坦初始猜测
    in_left = in_right = None                    # 反射边界入射(镜像回代)

    for it in range(max_iter):
        # 固定源: 散射 + 裂变(含 1/k)
        S = (sigma_s + nu_sigma_f / k_eff) * phi / 2.0
        psi, out_left_neg, out_right_pos = sn_sweep(
            S, mu, w, dx, n_cells, sigma_t, bc_x0, bc_x1,
            in_left=in_left, in_right=in_right)

        # 反射边界镜像回代 (高斯点关于 mu=0 对称, 直接倒序)
        if bc_x0 == 'R':
            in_left = out_left_neg[::-1].copy()    # x=0: 入射(mu>0) = 出射(mu<0)镜像
        if bc_x1 == 'R':
            in_right = out_right_pos[::-1].copy()  # x=1: 入射(mu<0) = 出射(mu>0)镜像

        phi_new = np.sum(w[:, None] * psi, axis=0)

        # 幂迭代更新 k: k_{n+1} = k_n * ∫νσf φ_{n+1} / ∫νσf φ_n
        f_old = np.sum(nu_sigma_f * phi) * dx
        f_new = np.sum(nu_sigma_f * phi_new) * dx
        k_new = k_eff * f_new / f_old

        # 归一化, 防止量级漂移
        phi_new = phi_new / np.mean(phi_new)

        err_k = abs(k_new - k_eff)
        err_phi = np.max(np.abs(phi_new - phi) / (np.abs(phi_new) + 1e-30))
        k_eff, phi = k_new, phi_new

        if err_k < tol_k and err_phi < tol_phi:
            # 收敛后再做一次自洽扫描, 保证 psi/phi 与最终 k 一致
            S = (sigma_s + nu_sigma_f / k_eff) * phi / 2.0
            psi, _, _ = sn_sweep(S, mu, w, dx, n_cells, sigma_t, bc_x0, bc_x1,
                                 in_left=in_left, in_right=in_right)
            phi = np.sum(w[:, None] * psi, axis=0)
            phi = phi / np.mean(phi)
            print(f"  幂迭代收敛: iter={it+1}, err_k={err_k:.2e}, err_phi={err_phi:.2e}")
            break
    else:
        print(f"  警告: 幂迭代未收敛 (max_iter={max_iter}), err_k={err_k:.2e}")

    return x_e, x_c, phi, psi, mu, w, k_eff


def main():
    p = argparse.ArgumentParser(description='S32 finite-difference eigenvalue reference (CASE2)')
    p.add_argument('--sn_order', type=int, default=32)
    p.add_argument('--n_cells', type=int, default=500)
    p.add_argument('--sigma_t', type=float, default=1.0)
    p.add_argument('--sigma_s', type=float, default=0.7)
    p.add_argument('--nu_sigma_f', type=float, default=0.8)
    p.add_argument('--bc_x0', type=str, default='R', choices=['V', 'R'])
    p.add_argument('--bc_x1', type=str, default='V', choices=['V', 'R'])
    p.add_argument('--out', type=str, default='sn32_CASE2_eigenvalue.npz')
    args = p.parse_args()

    print(f"S{args.sn_order} 本征值基准: σt={args.sigma_t}, σs={args.sigma_s}, "
          f"νσf={args.nu_sigma_f}, BC=({args.bc_x0},{args.bc_x1}), cells={args.n_cells}")

    x_e, x_c, phi_c, psi_c, mu, w, k_eff = sn_eigenvalue_solve(
        sn_order=args.sn_order, n_cells=args.n_cells,
        sigma_t=args.sigma_t, sigma_s=args.sigma_s, nu_sigma_f=args.nu_sigma_f,
        bc_x0=args.bc_x0, bc_x1=args.bc_x1)

    # 网格边通量 (线性插值)
    x_nodes = x_e
    phi_nodes = np.concatenate([[phi_c[0]], 0.5 * (phi_c[:-1] + phi_c[1:]), [phi_c[-1]]])
    phi_nodes = phi_nodes / np.mean(phi_nodes)     # 归一化 mean=1 (与训练脚本一致)

    # 中子平衡诊断: 产生率 = 吸收率 + 泄漏率 (以 k_eff 验证)
    sigma_a = args.sigma_t - args.sigma_s
    J = np.sum(w[:, None] * mu[:, None] * psi_c, axis=0)
    leak = (abs(J[0]) if args.bc_x0 == 'V' else 0.0) + (abs(J[-1]) if args.bc_x1 == 'V' else 0.0)
    absorb = np.sum(sigma_a * phi_c) * (x_c[1] - x_c[0])
    fiss = np.sum(args.nu_sigma_f * phi_c) * (x_c[1] - x_c[0])
    k_balance = fiss / (absorb + leak)
    print(f"  k_eff (幂迭代)   = {k_eff:.6f}")
    print(f"  k_eff (中子平衡) = {k_balance:.6f}   (两者应一致)")
    print(f"  phi范围: [{phi_c.min():.4f}, {phi_c.max():.4f}] (已归一化 mean=1)")

    np.savez(args.out,
             x=x_nodes, scalar_flux=phi_nodes, keff=np.float64(k_eff),
             x_centers=x_c, phi_centers=phi_c,
             mu=mu, w=w, psi_centers=psi_c)
    print(f"  已保存: {args.out} (含 x / scalar_flux / keff, 可直接用于 --reference)")


if __name__ == '__main__':
    main()
