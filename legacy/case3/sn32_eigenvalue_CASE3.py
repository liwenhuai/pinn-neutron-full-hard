#!/usr/bin/env python3
"""
sn32_eigenvalue_CASE3.py — 一维多区域本征值问题 SN(S32) 有限差分基准解

与 train_node.py (CASE3 / case4_3region 默认参数) 求解的方程严格一致:
    mu * dpsi/dx + sigma_t(r) * psi = (sigma_s(r) * phi + nu_sigma_f(r) * phi / k_eff) / 2
    默认: x_end=1.0, 界面 x=[0.5, 0.6], 3 区域
          sigma_t = [1.0, 0.9, 0.8]
          sigma_s = [0.7, 0.85, 0.75]
          nu_sigma_f = [0.8, 0.0, 0.0]   (仅区域0为裂变材料)
          左边界反射(R), 右边界真空(V)

离散格式:
    角度: S32 高斯-勒让德求积
    空间: 菱形差分 (Diamond Difference), 二阶精度, 网格边界与材料界面对齐
    迭代: 幂迭代 (Power Iteration)

用法:
    python sn32_eigenvalue_CASE3.py
    python sn32_eigenvalue_CASE3.py --n_cells 600 1500 --out sn32_case4_3region.npz

输出 npz 包含 train_node.py --reference 所需的键:
    x, scalar_flux (已归一化 mean=1), keff
    另附 interfaces / sigma_t / sigma_s / nu_sigma_f / x_end / bc_left / bc_right
    以及 x_centers / phi_centers / psi_centers / mu / w
"""

import argparse
import numpy as np
from numpy.polynomial.legendre import leggauss


def build_mesh(interfaces, x_end, n_cells_list):
    """按区域分别均匀剖分, 保证网格边界与材料界面对齐.
    返回网格边 x_e 与每个网格中心所属区域 rid."""
    bounds = [0.0] + list(interfaces) + [x_end]
    x_e_parts = []
    for i, nc in enumerate(n_cells_list):
        part = np.linspace(bounds[i], bounds[i + 1], nc + 1)
        x_e_parts.append(part if i == 0 else part[1:])
    x_e = np.concatenate(x_e_parts)
    x_c = 0.5 * (x_e[:-1] + x_e[1:])
    rid = np.zeros(len(x_c), dtype=int)
    for i, xi in enumerate(interfaces):
        rid[x_c > xi] = i + 1
    return x_e, x_c, rid


def sn_sweep(S, mu, w, x_e, sigma_t_c, bc_left, bc_right,
             in_left=None, in_right=None):
    """变网格菱形差分扫描. sigma_t_c 为网格中心处总截面."""
    n_cells = len(S)
    dx = np.diff(x_e)
    pos = mu > 0
    mu_pos, mu_neg = mu[pos], mu[~pos]

    psi = np.zeros((len(mu), n_cells))
    out_right_pos = np.zeros(len(mu_pos))
    edge_left = np.zeros(len(mu_pos)) if in_left is None else in_left.copy()
    for m in range(len(mu_pos)):
        mm = mu_pos[m]
        a = mm / dx + sigma_t_c / 2.0
        b = mm / dx - sigma_t_c / 2.0
        edge_in = edge_left[m]
        for i in range(n_cells):
            edge_out = (S[i] + b[i] * edge_in) / a[i]
            psi[np.where(pos)[0][m], i] = 0.5 * (edge_in + edge_out)
            edge_in = edge_out
        out_right_pos[m] = edge_in

    out_left_neg = np.zeros(len(mu_neg))
    edge_right = np.zeros(len(mu_neg)) if in_right is None else in_right.copy()
    for m in range(len(mu_neg)):
        am = abs(mu_neg[m])
        a = am / dx + sigma_t_c / 2.0
        b = am / dx - sigma_t_c / 2.0
        edge_in = edge_right[m]
        for i in range(n_cells - 1, -1, -1):
            edge_out = (S[i] + b[i] * edge_in) / a[i]
            psi[np.where(~pos)[0][m], i] = 0.5 * (edge_in + edge_out)
            edge_in = edge_out
        out_left_neg[m] = edge_in

    return psi, out_left_neg, out_right_pos


def sn_eigenvalue_multiregion(sn_order=32, interfaces=(0.5, 0.6), x_end=1.0,
                              sigma_t=(1.0, 0.9, 0.8), sigma_s=(0.7, 0.85, 0.75),
                              nu_sigma_f=(0.8, 0.0, 0.0),
                              bc_left='R', bc_right='V',
                              n_cells_list=(500, 100, 400),
                              tol=1e-10, max_iter=5000):
    """多区域幂迭代求解 k_eff 与本征通量."""

    sigma_t = np.asarray(sigma_t, dtype=float)
    sigma_s = np.asarray(sigma_s, dtype=float)
    nu_sigma_f = np.asarray(nu_sigma_f, dtype=float)

    mu, w = leggauss(sn_order)
    idx = np.argsort(mu)
    mu, w = mu[idx], w[idx]

    x_e, x_c, rid = build_mesh(interfaces, x_end, n_cells_list)
    n_cells = len(x_c)
    dx_cell = np.diff(x_e)

    st_c = sigma_t[rid]
    ss_c = sigma_s[rid]
    sf_c = nu_sigma_f[rid]

    k_eff = 1.0
    phi = np.ones(n_cells)
    in_left = in_right = None

    for it in range(max_iter):
        S = (ss_c + sf_c / k_eff) * phi / 2.0
        psi, out_left_neg, out_right_pos = sn_sweep(
            S, mu, w, x_e, st_c, bc_left, bc_right,
            in_left=in_left, in_right=in_right)

        if bc_left == 'R':
            in_left = out_left_neg[::-1].copy()
        if bc_right == 'R':
            in_right = out_right_pos[::-1].copy()

        phi_new = np.sum(w[:, None] * psi, axis=0)

        f_old = np.sum(sf_c * phi * dx_cell)
        f_new = np.sum(sf_c * phi_new * dx_cell)
        k_new = k_eff * f_new / f_old

        phi_new = phi_new / np.mean(phi_new)

        err_k = abs(k_new - k_eff)
        err_phi = np.max(np.abs(phi_new - phi) / (np.abs(phi_new) + 1e-30))
        k_eff, phi = k_new, phi_new

        if err_k < tol and err_phi < tol:
            S = (ss_c + sf_c / k_eff) * phi / 2.0
            psi, _, _ = sn_sweep(S, mu, w, x_e, st_c, bc_left, bc_right,
                                 in_left=in_left, in_right=in_right)
            phi = np.sum(w[:, None] * psi, axis=0)
            phi = phi / np.mean(phi)
            print(f"  幂迭代收敛: iter={it+1}, err_k={err_k:.2e}, err_phi={err_phi:.2e}")
            break
    else:
        print(f"  警告: 幂迭代未收敛, err_k={err_k:.2e}")

    return x_e, x_c, rid, phi, psi, mu, w, k_eff


def main():
    p = argparse.ArgumentParser(description='S32 multi-region eigenvalue reference (CASE3)')
    p.add_argument('--sn_order', type=int, default=32)
    p.add_argument('--x_end', type=float, default=1.0)
    p.add_argument('--interfaces', type=float, nargs='+', default=[0.5, 0.6])
    p.add_argument('--sigma_t', type=float, nargs='+', default=[1.0, 0.9, 0.8])
    p.add_argument('--sigma_s', type=float, nargs='+', default=[0.7, 0.85, 0.75])
    p.add_argument('--nu_sigma_f', type=float, nargs='+', default=[0.8, 0.0, 0.0])
    p.add_argument('--bc_left', type=str, default='R', choices=['V', 'R'])
    p.add_argument('--bc_right', type=str, default='V', choices=['V', 'R'])
    p.add_argument('--n_cells', type=int, nargs='+', default=[500, 100, 400],
                   help='各区域网格数 (长度与区域数一致)')
    p.add_argument('--out', type=str, default='sn32_case4_3region.npz')
    args = p.parse_args()

    n_reg = len(args.interfaces) + 1
    assert len(args.sigma_t) == len(args.sigma_s) == len(args.nu_sigma_f) == n_reg
    if len(args.n_cells) == 1:
        args.n_cells = args.n_cells * n_reg
    assert len(args.n_cells) == n_reg

    print(f"S{args.sn_order} 多区域本征值基准: 界面={args.interfaces}, "
          f"σt={args.sigma_t}, σs={args.sigma_s}, νσf={args.nu_sigma_f}, "
          f"BC=({args.bc_left},{args.bc_right}), cells={args.n_cells}")

    x_e, x_c, rid, phi_c, psi_c, mu, w, k_eff = sn_eigenvalue_multiregion(
        sn_order=args.sn_order, interfaces=args.interfaces, x_end=args.x_end,
        sigma_t=args.sigma_t, sigma_s=args.sigma_s, nu_sigma_f=args.nu_sigma_f,
        bc_left=args.bc_left, bc_right=args.bc_right, n_cells_list=args.n_cells)

    # 网格边通量 (线性插值; 界面处左右极限相同, 通量连续)
    x_nodes = x_e
    phi_nodes = np.concatenate([[phi_c[0]], 0.5 * (phi_c[:-1] + phi_c[1:]), [phi_c[-1]]])
    phi_nodes = phi_nodes / np.mean(phi_nodes)

    # 中子平衡诊断
    sigma_t = np.asarray(args.sigma_t)
    sigma_s = np.asarray(args.sigma_s)
    nu_sigma_f = np.asarray(args.nu_sigma_f)
    sa_c = (sigma_t - sigma_s)[rid]
    sf_c = nu_sigma_f[rid]
    dx_cell = np.diff(x_e)
    J = np.sum(w[:, None] * mu[:, None] * psi_c, axis=0)
    leak = (abs(J[0]) if args.bc_left == 'V' else 0.0) + \
           (abs(J[-1]) if args.bc_right == 'V' else 0.0)
    absorb = np.sum(sa_c * phi_c * dx_cell)
    fiss = np.sum(sf_c * phi_c * dx_cell)
    k_balance = fiss / (absorb + leak)
    print(f"  k_eff (幂迭代)   = {k_eff:.6f}")
    print(f"  k_eff (中子平衡) = {k_balance:.6f}   (两者应一致)")
    print(f"  phi范围: [{phi_c.min():.4f}, {phi_c.max():.4f}] (已归一化 mean=1)")

    np.savez(args.out,
             x=x_nodes, scalar_flux=phi_nodes, keff=np.float64(k_eff),
             interfaces=np.array(args.interfaces),
             sigma_t=sigma_t, sigma_s=sigma_s, nu_sigma_f=nu_sigma_f,
             x_end=args.x_end, bc_left=args.bc_left, bc_right=args.bc_right,
             x_centers=x_c, phi_centers=phi_c, region_id=rid,
             mu=mu, w=w, psi_centers=psi_c)
    print(f"  已保存: {args.out} (含 x / scalar_flux / keff, 可直接用于 --reference)")


if __name__ == '__main__':
    main()
