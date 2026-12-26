#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sn3d_s4_fd_solver.py

3D Cartesian conservative-fixup diamond-difference S_N k-eigenvalue solver,
using the SAME level-symmetric S4 quadrature (24 directions) as the PINN
training code, so the result k_SN(S4) is the *exact* solution of the
S4-discretized problem — the correct reference to discriminate:

    Possibility A: CHAR solves the S4 problem exactly (IE's agreement with
                   OpenMC is coincidental error cancellation)
        -> k_SN(S4) should come out near 0.474
    Possibility B: CHAR has a genuine projection bias
        -> k_SN(S4) should come out near 0.4835 (OpenMC value)

Geometry / materials / BCs are read from a training checkpoint
('args' dict inside *.pt) to guarantee an identical setup.

Boundary conditions: vacuum or reflective on each of the 6 faces.
Reflective BCs use the mirrored direction's outgoing boundary flux lagged
by one outer iteration (standard practice, converges well for k-eigenvalue).

Usage:
    python sn3d_s4_fd_solver.py \
        --ckpt 3d_v8_all_hard_buffer_seed20_method_iterative_ie_outer_20.pt \
        --mesh 60 --ref 0.483528

    # mesh convergence check (recommended):
    python sn3d_s4_fd_solver.py --ckpt xxx.pt --mesh 40 60 80

Optional speedup: pip install numba (falls back to pure numpy if absent).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

# ============================================================
# Level-symmetric (LS) quadrature: identical constants to the training code
#   S4: 24 dirs, min|mu|=0.3500212 | S6: 48 dirs, min|mu|=0.2666355
#   S8: 80 dirs, min|mu|=0.2182179
# Per-octant patterns (published LS tables, weights sum to 1 per octant,
# scaled to 4*pi over the sphere):
#   S4: (a,a,b) perms x3,                 w = 1/3
#   S6: (a,a,c) perms x3 (w=0.1761263),   (a,b,b) perms x3 (w=0.1572071)
#   S8: (a,a,d) perms x3 (w=0.1209877),   (a,b,c) perms x6 (w=0.0907407),
#       (b,b,b) x1       (w=0.0925926)
# ============================================================
_LS_TABLES = {
    4: dict(mu=[0.3500212, 0.8688903],
            patterns=[((0, 0, 1), 1.0 / 3.0)]),
    6: dict(mu=[0.2666355, 0.6815076, 0.9261808],
            patterns=[((0, 0, 2), 0.1761263),
                      ((0, 1, 1), 0.1572071)]),
    8: dict(mu=[0.2182179, 0.5773503, 0.7867958, 0.9511897],
            patterns=[((0, 0, 3), 0.1209877),
                      ((0, 1, 2), 0.0907407),
                      ((1, 1, 1), 0.0925926)]),
}


def _permutations(triple):
    """Unique index permutations of a 3-tuple."""
    from itertools import permutations as _perms
    return sorted(set(_perms(triple)))


def generate_ls(sn_order):
    """Generate LS quadrature; weights sum to 4*pi."""
    if sn_order not in _LS_TABLES:
        raise ValueError(f'LS table only tabulated for S4/S6/S8, got {sn_order}')
    tab = _LS_TABLES[sn_order]
    mu_vals = tab['mu']
    dirs, wts = [], []
    for pattern, wp in tab['patterns']:
        for perm in _permutations(pattern):
            base = (mu_vals[perm[0]], mu_vals[perm[1]], mu_vals[perm[2]])
            for sx in (1, -1):
                for sy in (1, -1):
                    for sz in (1, -1):
                        dirs.append((sx * base[0], sy * base[1], sz * base[2]))
                        wts.append(wp)
    mu = np.array(dirs, dtype=np.float64)
    w = np.array(wts, dtype=np.float64)
    # octant weights sum to 1 -> total 8; rescale to 4*pi
    w *= 4.0 * np.pi / w.sum()
    return mu, w


def generate_product(order):
    """Independent Gauss-Legendre polar x uniform azimuthal product rule.

    ``order`` is the number of polar and azimuthal nodes, hence order**2
    full-sphere directions. This is deliberately not the level-symmetric
    family used to train CASE7 and provides an independent angular check.
    """
    if order % 2:
        raise ValueError('product order must be even')
    polar, wp = roots_legendre(order)
    az = (np.arange(order) + 0.5) * 2.0 * np.pi / order
    wa = np.full(order, 2.0 * np.pi / order)
    zz, aa = np.meshgrid(polar, az, indexing='ij')
    ww = (wp[:, None] * wa[None, :]).reshape(-1)
    zz = zz.reshape(-1)
    aa = aa.reshape(-1)
    st = np.sqrt(1.0 - zz ** 2)
    mu = np.column_stack((st * np.cos(aa), st * np.sin(aa), zz))
    assert abs(ww.sum() - 4.0 * np.pi) < 1e-10
    return mu, ww


# ============================================================
# Optional numba acceleration
# ============================================================
try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False
    def njit(*a, **k):
        def deco(f):
            return f
        return deco


@njit(cache=True)
def sweep_all(mu, w, sig_t_map, q, nx, ny, nz, dx, dy, dz,
              fx_prev, fy_prev, fz_prev,
              refl_x0, refl_x1, refl_y0, refl_y1, refl_z0, refl_z1,
              mirror_x, mirror_y, mirror_z):
    """One transport sweep over all directions.
    fx_prev: (n_dir, 2, ny, nz) outgoing flux on x-faces from previous iter
    fy_prev: (n_dir, 2, nx, nz); fz_prev: (n_dir, 2, nx, ny)
    refl_*: bool, whether that face is reflective (else vacuum).
    Returns phi, fx, fy, fz (current-iterate outgoing face fluxes)."""
    n_dir = mu.shape[0]
    phi = np.zeros((nx, ny, nz))
    fx = np.zeros((n_dir, 2, ny, nz))
    fy = np.zeros((n_dir, 2, nx, nz))
    fz = np.zeros((n_dir, 2, nx, ny))

    for d in range(n_dir):
        ux, uy, uz = mu[d, 0], mu[d, 1], mu[d, 2]
        ax = 2.0 * abs(ux) / dx
        ay = 2.0 * abs(uy) / dy
        az = 2.0 * abs(uz) / dz
        denom_add = ax + ay + az

        # Precomputed nearest-direction mirrors are valid for both LS and
        # product quadratures. Exact float equality is not: trig evaluation
        # need not produce bit-identical components in mirrored octants.
        d_mx = mirror_x[d]
        d_my = mirror_y[d]
        d_mz = mirror_z[d]

        psi = np.zeros((nx, ny, nz))

        # in-face flux arrays, marched plane by plane (same recurrence as the
        # 2D reference: downstream cell receives the UPSTREAM OUTGOING FACE
        # flux 2*psi_c - psi_in, not the upstream cell average)
        xface = np.zeros((ny, nz))   # flux crossing the current x-plane
        yface = np.zeros((nx, nz))
        zface = np.zeros((nx, ny))
        # initialize with boundary incoming fluxes
        for j in range(ny):
            for k in range(nz):
                if ux > 0:      # enters at x-min
                    xface[j, k] = fx_prev[d_mx, 0, j, k] if refl_x0 else 0.0
                else:           # enters at x-max
                    xface[j, k] = fx_prev[d_mx, 1, j, k] if refl_x1 else 0.0
        for i in range(nx):
            for k in range(nz):
                if uy > 0:
                    yface[i, k] = fy_prev[d_my, 0, i, k] if refl_y0 else 0.0
                else:
                    yface[i, k] = fy_prev[d_my, 1, i, k] if refl_y1 else 0.0
        for i in range(nx):
            for j in range(ny):
                if uz > 0:
                    zface[i, j] = fz_prev[d_mz, 0, i, j] if refl_z0 else 0.0
                else:
                    zface[i, j] = fz_prev[d_mz, 1, i, j] if refl_z1 else 0.0

        if ux > 0:
            irange = range(nx)
        else:
            irange = range(nx - 1, -1, -1)
        if uy > 0:
            jrange = range(ny)
        else:
            jrange = range(ny - 1, -1, -1)
        if uz > 0:
            krange = range(nz)
        else:
            krange = range(nz - 1, -1, -1)

        for i in irange:
            for j in jrange:
                for k in krange:
                    px = xface[j, k]
                    py = yface[i, k]
                    pz = zface[i, j]

                    st = sig_t_map[i, j, k]
                    qc = q[i, j, k]
                    # Diamond difference with conservative zero-flux fixup.
                    # If an outgoing DD face value is negative, impose zero on
                    # that face and solve the CELL BALANCE again.  Unlike the
                    # historical independent clipping of psi_c/ox/oy/oz, this
                    # preserves sigma_t*psi_c + divergence = q at every cell.
                    fixed_x = False
                    fixed_y = False
                    fixed_z = False
                    for fix_iter in range(7):
                        denom = st
                        numer = qc
                        if fixed_x:
                            numer += 0.5 * ax * px
                        else:
                            denom += ax
                            numer += ax * px
                        if fixed_y:
                            numer += 0.5 * ay * py
                        else:
                            denom += ay
                            numer += ay * py
                        if fixed_z:
                            numer += 0.5 * az * pz
                        else:
                            denom += az
                            numer += az * pz
                        psi_c = numer / denom
                        ox = 0.0 if fixed_x else 2.0 * psi_c - px
                        oy = 0.0 if fixed_y else 2.0 * psi_c - py
                        oz = 0.0 if fixed_z else 2.0 * psi_c - pz
                        new_fix = ((ox < 0.0 and not fixed_x) or
                                   (oy < 0.0 and not fixed_y) or
                                   (oz < 0.0 and not fixed_z))
                        if not new_fix:
                            break
                        if ox < 0.0:
                            fixed_x = True
                        if oy < 0.0:
                            fixed_y = True
                        if oz < 0.0:
                            fixed_z = True
                    psi[i, j, k] = psi_c

                    # march outgoing face fluxes downstream
                    xface[j, k] = ox
                    yface[i, k] = oy
                    zface[i, j] = oz

        # record outgoing boundary fluxes on exit faces (final plane values)
        if ux > 0:
            for j in range(ny):
                for k in range(nz):
                    fx[d, 1, j, k] = xface[j, k]
        else:
            for j in range(ny):
                for k in range(nz):
                    fx[d, 0, j, k] = xface[j, k]
        if uy > 0:
            for i in range(nx):
                for k in range(nz):
                    fy[d, 1, i, k] = yface[i, k]
        else:
            for i in range(nx):
                for k in range(nz):
                    fy[d, 0, i, k] = yface[i, k]
        if uz > 0:
            for i in range(nx):
                for j in range(ny):
                    fz[d, 1, i, j] = zface[i, j]
        else:
            for i in range(nx):
                for j in range(ny):
                    fz[d, 0, i, j] = zface[i, j]
        phi += w[d] * psi
    return phi, fx, fy, fz


# ============================================================
# Problem setup from training checkpoint
# ============================================================
def reflection_indices(mu):
    """Nearest mirrored directions, with an explicit geometric error check."""
    indices = []
    for axis in range(3):
        target = np.array(mu, copy=True)
        target[:, axis] *= -1.0
        distance = ((target[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
        idx = distance.argmin(axis=1)
        err = np.sqrt(distance[np.arange(len(mu)), idx].max())
        if err > 1e-10:
            raise ValueError(f'Quadrature is not closed under reflection on axis {axis}: {err}')
        indices.append(idx.astype(np.int64))
    return indices


def load_problem_from_ckpt(ckpt_path):
    import torch
    ckpt = torch.load(ckpt_path, map_location='cpu')
    a = ckpt['args']
    g = lambda k, d=None: a[k] if k in a else d
    prob = dict(
        x_end=float(g('x_end')), y_end=float(g('y_end')), z_end=float(g('z_end')),
        interfaces_x=list(g('interfaces_x', [])),
        interfaces_y=list(g('interfaces_y', [])),
        interfaces_z=list(g('interfaces_z', [])),
        sigma_t=[float(v) for v in g('sigma_t')],
        sigma_s=[float(v) for v in g('sigma_s')],
        nu_sigma_f=[float(v) for v in g('nu_sigma_f')],
        bc=dict(left=g('bc_left', 'vacuum'), right=g('bc_right', 'vacuum'),
                bottom=g('bc_bottom', 'vacuum'), top=g('bc_top', 'vacuum'),
                front=g('bc_front', 'vacuum'), back=g('bc_back', 'vacuum')),
    )
    # normalize BC labels: accept 'R'/'reflective', 'V'/'vacuum' (any case)
    prob['bc'] = {face: ('reflective' if str(v).strip().lower().startswith('r')
                         else 'vacuum')
                  for face, v in prob['bc'].items()}
    print('[CKPT] problem loaded from checkpoint args:')
    for k in ['x_end', 'y_end', 'z_end', 'interfaces_x', 'interfaces_y',
              'interfaces_z', 'sigma_t', 'sigma_s', 'nu_sigma_f']:
        print(f'   {k} = {prob[k]}')
    print(f'   bc = {prob["bc"]}')
    return prob


def build_material_maps(prob, nx, ny, nz):
    """Cell-center region lookup. Region ordering (x fastest):
       region = iz*(nrx*nry) + iy*nrx + ix  — MUST match the training net.
       If your net3d uses a different ordering, adjust here."""
    x = (np.arange(nx) + 0.5) * prob['x_end'] / nx
    y = (np.arange(ny) + 0.5) * prob['y_end'] / ny
    z = (np.arange(nz) + 0.5) * prob['z_end'] / nz
    ix = np.searchsorted(prob['interfaces_x'], x)
    iy = np.searchsorted(prob['interfaces_y'], y)
    iz = np.searchsorted(prob['interfaces_z'], z)
    nrx = len(prob['interfaces_x']) + 1
    nry = len(prob['interfaces_y']) + 1
    nrz = len(prob['interfaces_z']) + 1
    IX, IY, IZ = np.meshgrid(ix, iy, iz, indexing='ij')
    # Match net3d_8region.py exactly: x is the outermost region index.
    reg = IX * (nry * nrz) + IY * nrz + IZ
    sig_t = np.asarray(prob['sigma_t'], dtype=np.float64)[reg]
    sig_s = np.asarray(prob['sigma_s'], dtype=np.float64)[reg]
    nusf = np.asarray(prob['nu_sigma_f'], dtype=np.float64)[reg]
    return sig_t, sig_s, nusf


def solve(prob, nx, ny, nz, tol=1e-7, max_iter=3000, sn_order=4):
    dx = prob['x_end'] / nx
    dy = prob['y_end'] / ny
    dz = prob['z_end'] / nz
    sig_t, sig_s, nusf = build_material_maps(prob, nx, ny, nz)
    mu, w = generate_ls(sn_order)
    mirrors = reflection_indices(mu)
    print(f'[QUAD] level-symmetric S{sn_order}: {len(w)} directions, '
          f'min|mu|={np.min(np.abs(mu)):.4f}')
    n_dir = len(w)

    bc = prob['bc']
    R = dict(x0=(bc['left'] == 'reflective'), x1=(bc['right'] == 'reflective'),
             y0=(bc['bottom'] == 'reflective'), y1=(bc['top'] == 'reflective'),
             z0=(bc['front'] == 'reflective'), z1=(bc['back'] == 'reflective'))
    print(f'[BC] reflective faces: {[k for k, v in R.items() if v] or "none"}')

    fx = np.zeros((n_dir, 2, ny, nz))
    fy = np.zeros((n_dir, 2, nx, nz))
    fz = np.zeros((n_dir, 2, nx, ny))

    phi = np.ones((nx, ny, nz))
    k = 1.0
    dV = dx * dy * dz
    for it in range(1, max_iter + 1):
        # isotropic per-direction source: total source / (4*pi)
        q = (sig_s * phi + nusf * phi / k) / (4.0 * np.pi)
        phi_new, fx, fy, fz = sweep_all(
            mu, w, sig_t, q, nx, ny, nz, dx, dy, dz, fx, fy, fz,
            R['x0'], R['x1'], R['y0'], R['y1'], R['z0'], R['z1'], *mirrors)
        num = np.sum(nusf * phi_new) * dV
        den = np.sum(nusf * phi) * dV
        k_new = k * num / (den + 1e-30)
        phi_new /= (np.sum(nusf * phi_new) * dV + 1e-30)
        err_k = abs(k_new - k)
        err_phi = np.max(np.abs(phi_new - phi) / (np.abs(phi_new) + 1e-30))
        phi, k = phi_new, k_new
        if it % 20 == 0 or it <= 5:
            print(f'  iter {it:4d}: k={k:.6f}  dk={err_k:.2e}  dphi={err_phi:.2e}')
        if err_k < tol and err_phi < 1e-4:
            print(f'  converged at iter {it}')
            break
    return k, phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, required=True,
                    help='training checkpoint containing args dict')
    ap.add_argument('--sn', type=int, default=4, choices=[4, 6, 8],
                    help='S_N order (level-symmetric): 4->24 dirs, '
                         '6->48 dirs, 8->80 dirs')
    ap.add_argument('--mesh', type=int, nargs='+', default=[60])
    ap.add_argument('--ref', type=float, default=0.483528,
                    help='OpenMC reference k_eff')
    ap.add_argument('--tol', type=float, default=1e-7)
    ap.add_argument('--output', type=str, default='sn3d_s4_result.npz')
    args = ap.parse_args()

    if not HAVE_NUMBA:
        print('[INFO] numba not found; pure-numpy sweep will be slow. '
              'Recommend: pip install numba')

    prob = load_problem_from_ckpt(args.ckpt)

    print('\n' + '=' * 62)
    print(f'{"mesh":>8} {f"k_SN(S{args.sn})":>14} {"vs OpenMC (pcm)":>18}')
    print('=' * 62)
    for m in args.mesh:
        print(f'[RUN] mesh {m}^3')
        k, phi = solve(prob, m, m, m, tol=args.tol, sn_order=args.sn)
        dpcm = (k - args.ref) / args.ref * 1e5
        print(f'{m:>8} {k:>14.6f} {dpcm:>18.1f}')
        xc = (np.arange(m) + 0.5) * prob['x_end'] / m
        yc = (np.arange(m) + 0.5) * prob['y_end'] / m
        zc = (np.arange(m) + 0.5) * prob['z_end'] / m
        np.savez(args.output.replace('.npz', f'_s{args.sn}_{m}.npz'),
                 k_eff=k, phi=phi, mesh=m, sn_order=args.sn,
                 x=xc, y=yc, z=zc,
                 x_end=prob['x_end'], y_end=prob['y_end'], z_end=prob['z_end'])
    print('=' * 62)
    print(f'OpenMC reference: {args.ref}')
    print('Interpretation:')
    print('  k_SN(S4) ~ 0.474  -> Possibility A confirmed: CHAR is exact for the')
    print('                       S4 problem; IE/OpenMC agreement is coincidental.')
    print('  k_SN(S4) ~ 0.4835 -> Possibility B confirmed: quadrature error small;')
    print('                       CHAR has a genuine projection-induced bias.')


if __name__ == '__main__':
    main()