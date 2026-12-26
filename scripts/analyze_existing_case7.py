#!/usr/bin/env python3
"""Unified independent diagnostics for archived and controlled CASE7 outputs."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent


def region_map(x, y, z, st, ss, nf):
    ix = np.searchsorted([.5], x, side='left')
    iy = np.searchsorted([.5], y, side='left')
    iz = np.searchsorted([.5], z, side='left')
    reg = (ix[:, None, None] * 4 + iy[None, :, None] * 2 + iz[None, None, :])
    return np.asarray(st)[reg], np.asarray(ss)[reg], np.asarray(nf)[reg], reg


def transport_metrics(data, reference, surface_samples=10000, surface_replicates=200):
    x, y, z = (data[k] for k in ('x', 'y', 'z'))
    psi = np.asarray(data['angular_flux'], dtype=np.float64)
    w = np.asarray(data['w'], dtype=np.float64)
    k = float(data['keff'])
    # Archived output normalized scalar_flux but not angular_flux. Reconstruct
    # both from the angular array and apply one common normalization.
    phi = np.sum(psi * w, axis=-1)
    scale = phi.mean()
    zero_flux = bool(abs(scale) < 1e-12)
    if not zero_flux:
        phi, psi = phi / scale, psi / scale
    st, ss, nf, reg = region_map(x, y, z, data['sigma_t'], data['sigma_s'], data['nu_sigma_f'])
    derivatives = [np.gradient(psi, coord, axis=axis, edge_order=2)
                   for axis, coord in enumerate((x, y, z))]
    stream = sum(mu * deriv for mu, deriv in zip(
        (data['mu_x'], data['mu_y'], data['mu_z']), derivatives))
    source = (ss + nf / k)[..., None] * phi[..., None] / (4 * np.pi)
    residual = stream + st[..., None] * psi - source
    # The PINN grid contains both endpoints, whereas the deterministic grid is
    # cell-centered. Interpolate the PINN solution onto the reference grid so
    # that no extrapolation of either solution is required.
    rx, ry, rz = (reference[k] for k in ('x', 'y', 'z'))
    pinn_interp = RegularGridInterpolator((x, y, z), phi, bounds_error=True)
    RX, RY, RZ = np.meshgrid(rx, ry, rz, indexing='ij')
    phi_common = pinn_interp(np.column_stack((RX.ravel(), RY.ravel(), RZ.ravel()))).reshape(RX.shape)
    ref_phi = np.asarray(reference['phi'], dtype=np.float64)
    if not zero_flux:
        phi_common = phi_common / phi_common.mean()
    ref_phi = ref_phi / ref_phi.mean()
    _, _, _, ref_reg = region_map(rx, ry, rz, data['sigma_t'], data['sigma_s'], data['nu_sigma_f'])
    flux_l2 = np.linalg.norm(phi_common - ref_phi) / np.linalg.norm(ref_phi)
    region_l2 = {}
    region_residual = {}
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    vacuum_distance = np.minimum.reduce((1 - X, 1 - Y, 1 - Z))
    reflective_distance = np.minimum.reduce((X, Y, Z))
    interface_distance = np.minimum.reduce((np.abs(X - .5), np.abs(Y - .5), np.abs(Z - .5)))
    layer_masks = {
        'vacuum_only': (vacuum_distance < .05) & (reflective_distance >= .05),
        'reflective_only': (reflective_distance < .05) & (vacuum_distance >= .05),
        'vacuum_reflective_overlap': (vacuum_distance < .05) & (reflective_distance < .05),
        'interface_band': (interface_distance < .05),
        'bulk': (vacuum_distance >= .05) & (reflective_distance >= .05) & (interface_distance >= .05),
    }
    layer_residual = {
        name: dict(rms=float(np.sqrt(np.mean(residual[mask] ** 2))),
                   relative_to_source_rms=float(np.sqrt(np.mean(residual[mask] ** 2) /
                                                        np.mean(source[mask] ** 2))) if np.mean(source[mask] ** 2) > 1e-30 else float('nan'),
                   angular_value_count=int(residual[mask].size))
        for name, mask in layer_masks.items() if np.any(mask)
    }
    for r in range(8):
        ref_mask = ref_reg == r
        region_l2[str(r)] = float(np.linalg.norm((phi_common - ref_phi)[ref_mask]) /
                                  np.linalg.norm(ref_phi[ref_mask]))
        mask = reg == r
        region_residual[str(r)] = float(np.sqrt(np.mean(residual[mask] ** 2)))
    production = trapezoid(trapezoid(trapezoid(nf * phi, x, axis=0), y, axis=0), z, axis=0)
    absorption = trapezoid(trapezoid(trapezoid((st - ss) * phi, x, axis=0), y, axis=0), z, axis=0)
    leakage = 0.
    face_per_point = []
    for axis, side, sign, coords in ((0, 1, 1, (y, z)), (1, 1, 1, (x, z)), (2, 1, 1, (x, y))):
        boundary = np.take(psi, -1, axis=axis)
        mus = np.column_stack((data['mu_x'], data['mu_y'], data['mu_z']))[:, axis]
        outgoing = mus * sign > 0
        per_point = np.sum(boundary[..., outgoing] * (w[outgoing] * np.abs(mus[outgoing])), axis=-1)
        leakage += trapezoid(trapezoid(per_point, coords[0], axis=0), coords[1], axis=0)
        face_per_point.append(per_point)
    k_balance = production / (absorption + leakage) if absorption + leakage > 1e-30 else float('nan')
    balance_residual = ((production / k - absorption - leakage) / (production / k)
                        if abs(production / k) > 1e-30 else float('nan'))
    # Reproducible grid-based Monte Carlo estimator audit. This quantifies
    # spatial sampling noise at the implemented per-face sample count.
    rng = np.random.default_rng(20261214)
    estimates = []
    for per_point in face_per_point:
        flat = per_point.ravel()
        idx = rng.integers(0, len(flat), size=(surface_replicates, surface_samples))
        estimates.append(flat[idx].mean(axis=1))
    estimates = np.asarray(estimates)
    total_estimates = estimates.sum(axis=0)
    return dict(
        k_eff=k, reference_k_eff=float(reference['k_eff']), zero_flux=zero_flux,
        k_error_pcm=(k - float(reference['k_eff'])) / float(reference['k_eff']) * 1e5,
        normalized_flux_relative_l2=float(flux_l2),
        region_flux_relative_l2=region_l2,
        angular_residual_rms=float(np.sqrt(np.mean(residual ** 2))),
        angular_residual_relative_l2=float(np.linalg.norm(residual) / np.linalg.norm(source)) if np.linalg.norm(source) > 1e-30 else float('nan'),
        region_angular_residual_rms=region_residual,
        boundary_layer_angular_residual=layer_residual,
        production=float(production), absorption=float(absorption), leakage=float(leakage),
        k_balance=float(k_balance), balance_abs_gap=float(abs(k - k_balance)),
        relative_balance_residual=float(balance_residual),
        angular_flux_min=float(psi.min()), angular_negative_fraction=float(np.mean(psi < 0)),
        surface_estimator=dict(samples_per_face=surface_samples, replicates=surface_replicates,
                               leakage_mean=float(total_estimates.mean()),
                               leakage_std=float(total_estimates.std(ddof=1)),
                               leakage_relative_std=float(total_estimates.std(ddof=1) / abs(total_estimates.mean())) if abs(total_estimates.mean()) > 1e-30 else float('nan'),
                               leakage_reference=float(leakage)),
    )


def checkpoint_digest(path):
    import torch
    ckpt = torch.load(path, map_location='cpu')
    digest = hashlib.sha256()
    for name, tensor in sorted(ckpt['model_state_dict'].items()):
        digest.update(name.encode())
        digest.update(np.asarray(tensor).tobytes())
    return digest.hexdigest(), ckpt.get('args', {})


def config_values(path):
    values = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if ': ' in line:
            key, value = line.split(': ', 1)
            values[key] = value
    return values


def main():
    # Keep the long-budget same-quadrature diagnostics on their original S32
    # reference; they are a separate legacy protocol, not the OpenMC-controlled matrix.
    reference_path = ROOT / 'results' / 'reference_conservative' / 'product_s32' / 'product_s32_mesh80.npz'
    reference = np.load(reference_path)
    reference = {k: reference[k] for k in ('x', 'y', 'z', 'phi', 'k_eff')}
    archived = PROJECT / 'CASE7-3D-forward' / '计算3' / 'case3d_results'
    records = []
    for output in sorted(archived.glob('*/output.npz')):
        directory = output.parent
        cfg = config_values(directory / 'config.txt')
        dir_seed = int(re.search(r'_seed(\d+)_', directory.name).group(1))
        dir_sn = int(re.search(r'_SN(\d+)', directory.name).group(1))
        comparable = (int(cfg.get('seed', -1)) == dir_seed and
                      int(cfg.get('sn_order', -1)) == dir_sn and
                      int(cfg.get('n_layers', -1)) == 3 and
                      int(cfg.get('n_interior', -1)) == 8000 and
                      cfg.get('resume', '') not in ('True', 'true'))
        checkpoints = list(directory.glob('*final_ckpt.pt'))
        digest, ckpt_args = ('', {})
        if checkpoints:
            digest, ckpt_args = checkpoint_digest(checkpoints[0])
            comparable = comparable and int(ckpt_args.get('seed', -1)) == dir_seed
        else:
            comparable = False
        with np.load(output) as data:
            record = dict(name=directory.name, path=str(directory),
                          seed=dir_seed, sn_order=dir_sn,
                          bc_mode=cfg.get('bc_mode', ''), vacuum_mode=cfg.get('vacuum_mode', ''),
                          config_n_layers=int(cfg.get('n_layers', -1)),
                          config_n_interior=int(cfg.get('n_interior', -1)),
                          config_inner_epochs=int(cfg.get('inner_epochs', -1)),
                          config_outer_iters=int(cfg.get('n_outer_iters', -1)),
                          comparable_full_budget=comparable,
                          checkpoint_state_sha256=digest)
            record.update(transport_metrics(data, reference))
        records.append(record)
        print(directory.name, 'k=', record['k_eff'], 'comparable=', comparable, flush=True)
    digests = {}
    for r in records:
        if r['checkpoint_state_sha256']:
            digests.setdefault(r['checkpoint_state_sha256'], []).append(r['name'])
    duplicates = [v for v in digests.values() if len(v) > 1]
    result = dict(reference=dict(path=str(reference_path), k_eff=float(reference['k_eff'])),
                  records=records, duplicate_weight_groups=duplicates,
                  exclusion_note='Directories with inconsistent seed/order/configuration or missing final checkpoints are not independent comparable full-budget runs.')
    out = ROOT / 'results' / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'existing_case7_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    fields = ['name', 'seed', 'sn_order', 'bc_mode', 'vacuum_mode', 'comparable_full_budget',
              'k_eff', 'k_error_pcm', 'normalized_flux_relative_l2', 'angular_residual_relative_l2',
              'k_balance', 'balance_abs_gap', 'relative_balance_residual', 'angular_flux_min',
              'angular_negative_fraction', 'checkpoint_state_sha256']
    with (out / 'existing_case7_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({k: record.get(k) for k in fields})
    print('Duplicate weights:', duplicates)


if __name__ == '__main__':
    main()
