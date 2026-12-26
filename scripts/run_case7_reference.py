#!/usr/bin/env python3
"""Converged deterministic references for the original CASE7 configuration."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from sn3d_reference_solver import (build_material_maps, generate_ls,
                                   generate_product, load_problem_from_ckpt,
                                   reflection_indices, sweep_all, HAVE_NUMBA)


def neutron_balance(prob, phi, fx, fy, fz, mu, w, nx, ny, nz, k_eff):
    dx = prob['x_end'] / nx
    dy = prob['y_end'] / ny
    dz = prob['z_end'] / nz
    _, _, nusf = build_material_maps(prob, nx, ny, nz)
    sig_t, sig_s, _ = build_material_maps(prob, nx, ny, nz)
    production = float(np.sum(nusf * phi) * dx * dy * dz)
    absorption = float(np.sum((sig_t - sig_s) * phi) * dx * dy * dz)
    leak = 0.0
    faces = [
        ('left', mu[:, 0] < 0, -mu[:, 0], fx[:, 0], dy * dz),
        ('right', mu[:, 0] > 0, mu[:, 0], fx[:, 1], dy * dz),
        ('bottom', mu[:, 1] < 0, -mu[:, 1], fy[:, 0], dx * dz),
        ('top', mu[:, 1] > 0, mu[:, 1], fy[:, 1], dx * dz),
        ('front', mu[:, 2] < 0, -mu[:, 2], fz[:, 0], dx * dy),
        ('back', mu[:, 2] > 0, mu[:, 2], fz[:, 1], dx * dy),
    ]
    face_values = {}
    for name, mask, normal, boundary_flux, area in faces:
        if prob['bc'][name] == 'vacuum':
            value = float(np.sum((w[mask] * normal[mask])[:, None, None]
                                 * boundary_flux[mask]) * area)
            face_values[name] = value
            leak += value
    return {'production': production, 'absorption': absorption,
            'leakage': leak, 'k_balance': production / (absorption + leak),
            'relative_balance_residual': (production / k_eff - absorption - leak)
                                         / max(abs(production / k_eff), 1e-30),
            'vacuum_face_leakage': face_values}


def solve(prob, n, mu, w, tol=1e-8, max_iter=3000):
    nx = ny = nz = n
    dx = prob['x_end'] / nx
    dy = prob['y_end'] / ny
    dz = prob['z_end'] / nz
    sig_t, sig_s, nusf = build_material_maps(prob, nx, ny, nz)
    bc = prob['bc']
    flags = dict(x0=bc['left'] == 'reflective', x1=bc['right'] == 'reflective',
                 y0=bc['bottom'] == 'reflective', y1=bc['top'] == 'reflective',
                 z0=bc['front'] == 'reflective', z1=bc['back'] == 'reflective')
    mirrors = reflection_indices(mu)
    fx = np.zeros((len(w), 2, ny, nz))
    fy = np.zeros((len(w), 2, nx, nz))
    fz = np.zeros((len(w), 2, nx, ny))
    phi = np.ones((nx, ny, nz))
    k = 1.0
    history = []
    for it in range(1, max_iter + 1):
        q = (sig_s * phi + nusf * phi / k) / (4.0 * np.pi)
        phi_new, fx, fy, fz = sweep_all(
            mu, w, sig_t, q, nx, ny, nz, dx, dy, dz, fx, fy, fz,
            flags['x0'], flags['x1'], flags['y0'], flags['y1'], flags['z0'], flags['z1'], *mirrors)
        num = np.sum(nusf * phi_new) * dx * dy * dz
        den = np.sum(nusf * phi) * dx * dy * dz
        k_new = k * num / (den + 1e-30)
        norm = np.sum(nusf * phi_new) * dx * dy * dz + 1e-30
        phi_new /= norm
        err_k = abs(k_new - k)
        err_phi = float(np.max(np.abs(phi_new - phi) / (np.abs(phi_new) + 1e-30)))
        phi, k = phi_new, k_new
        if it <= 5 or it % 10 == 0:
            history.append({'iteration': it, 'k_eff': float(k), 'delta_k': float(err_k),
                            'max_relative_delta_phi': err_phi})
        if it % 20 == 0 or it <= 5:
            print(f'  iter {it:4d}: k={k:.9f} dk={err_k:.2e} dphi={err_phi:.2e}', flush=True)
        if err_k < tol and err_phi < 1e-5:
            break
    balance = neutron_balance(prob, phi, fx / norm, fy / norm, fz / norm,
                              mu, w, nx, ny, nz, k)
    return k, phi, history, balance, it


def permute_problem(prob, axes):
    """Permute spatial axes for a solver symmetry regression test."""
    names = ('x', 'y', 'z')
    ends = ('x_end', 'y_end', 'z_end')
    interfaces = ('interfaces_x', 'interfaces_y', 'interfaces_z')
    bc_by_axis = (('left', 'right'), ('bottom', 'top'), ('front', 'back'))
    out = dict(prob)
    out['bc'] = dict(prob['bc'])
    for new_axis, old_axis in enumerate(axes):
        out[ends[new_axis]] = prob[ends[old_axis]]
        out[interfaces[new_axis]] = prob[interfaces[old_axis]]
        out['bc'][bc_by_axis[new_axis][0]] = prob['bc'][bc_by_axis[old_axis][0]]
        out['bc'][bc_by_axis[new_axis][1]] = prob['bc'][bc_by_axis[old_axis][1]]
    nr = [len(prob[key]) + 1 for key in interfaces]
    st = np.asarray(prob['sigma_t']).reshape(nr)
    ss = np.asarray(prob['sigma_s']).reshape(nr)
    nf = np.asarray(prob['nu_sigma_f']).reshape(nr)
    out['sigma_t'] = np.transpose(st, axes=axes).reshape(-1).tolist()
    out['sigma_s'] = np.transpose(ss, axes=axes).reshape(-1).tolist()
    out['nu_sigma_f'] = np.transpose(nf, axes=axes).reshape(-1).tolist()
    return out


def self_test(prob):
    st, _, _ = build_material_maps(prob, 2, 2, 2)
    # (x,y,z)=(0.25,0.25,0.75) is region 1 in the training code.
    assert st[0, 0, 1] == prob['sigma_t'][1]
    mu, w = generate_ls(4)
    k0, _, _, _, _ = solve(prob, 8, mu, w, tol=1e-7, max_iter=1000)
    values = []
    for axes in ((1, 0, 2), (2, 1, 0)):
        kp, _, _, _, _ = solve(permute_problem(prob, axes), 8, mu, w,
                               tol=1e-7, max_iter=1000)
        values.append({'axes': axes, 'k_eff': kp, 'abs_difference': abs(kp - k0)})
        assert abs(kp - k0) < 2e-7, (k0, kp)
    return {'reference_k_eff': k0, 'permutations': values, 'passed': True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--family', choices=['ls', 'product'], default='ls')
    ap.add_argument('--orders', type=int, nargs='+', default=[4, 6, 8])
    ap.add_argument('--mesh', type=int, nargs='+', default=[20, 40, 60])
    ap.add_argument('--tol', type=float, default=1e-8)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prob = load_problem_from_ckpt(str(args.ckpt))
    if not HAVE_NUMBA:
        raise RuntimeError('numba is required for the production reference sweep')
    summary = {'problem': prob, 'family': args.family, 'numba': HAVE_NUMBA,
               'spatial_scheme': 'diamond difference with conservative zero-outgoing-flux fixup',
               'tolerance': args.tol, 'balance_gate': 1e-6, 'runs': []}
    if args.self_test:
        print('[SELF-TEST] material indexing and axis-permutation symmetry', flush=True)
        summary['self_test'] = self_test(prob)
        (args.output / 'self_test.json').write_text(
            json.dumps(summary['self_test'], indent=2), encoding='utf-8')
        print('[SELF-TEST] PASS', flush=True)
    for order in args.orders:
        mu, w = generate_ls(order) if args.family == 'ls' else generate_product(order)
        quad = {'order': order, 'direction_count': len(w),
                'weight_sum': float(w.sum()),
                'moment_x2': float(np.sum(w * mu[:, 0] ** 2)),
                'moment_x4': float(np.sum(w * mu[:, 0] ** 4)),
                'min_abs_component': float(np.abs(mu).min())}
        print(f'[QUADRATURE] {args.family} S{order}: {quad}', flush=True)
        for mesh in args.mesh:
            t0 = time.perf_counter()
            k, phi, history, balance, iterations = solve(prob, mesh, mu, w, args.tol)
            elapsed = time.perf_counter() - t0
            name = f'{args.family}_s{order}_mesh{mesh}'
            x = (np.arange(mesh) + 0.5) * prob['x_end'] / mesh
            y = (np.arange(mesh) + 0.5) * prob['y_end'] / mesh
            z = (np.arange(mesh) + 0.5) * prob['z_end'] / mesh
            np.savez_compressed(args.output / f'{name}.npz', k_eff=k, phi=phi,
                                x=x, y=y, z=z, mu=mu, w=w, mesh=mesh,
                                sn_order=order, quadrature_family=args.family)
            record = {'name': name, 'quadrature': quad, 'mesh': mesh,
                      'k_eff': float(k), 'iterations': iterations,
                      'wall_seconds': elapsed, 'balance': balance,
                      'history': history}
            balance_gap = abs(k - balance['k_balance'])
            balance_residual = abs(balance['relative_balance_residual'])
            if balance_gap > 1e-6 or balance_residual > 1e-6:
                raise RuntimeError(f'Conservation gate failed for {name}: '
                                   f'k gap={balance_gap:.3e}, residual={balance_residual:.3e}')
            record['conservation_gate_passed'] = True
            summary['runs'].append(record)
            (args.output / f'{name}.json').write_text(
                json.dumps(record, indent=2), encoding='utf-8')
            (args.output / 'summary.json').write_text(
                json.dumps(summary, indent=2), encoding='utf-8')
            print(f'[DONE] {name}: k={k:.9f}, balance={balance["k_balance"]:.9f}, '
                  f'{iterations} iterations, {elapsed:.2f} s', flush=True)


if __name__ == '__main__':
    main()
