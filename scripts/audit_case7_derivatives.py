#!/usr/bin/env python3
"""FP64 automatic-differentiation versus central-difference audit for CASE7."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'case7_training'))
from net3d_8region import HardInterfaceNet3D
from train_3d_8region import generate_level_symmetric_3d_np


def evaluate(model, points, directions):
    n, m = len(points), len(directions)
    args = (points[:, 0].repeat_interleave(m), points[:, 1].repeat_interleave(m),
            points[:, 2].repeat_interleave(m), directions[:, 0].repeat(n),
            directions[:, 1].repeat(n), directions[:, 2].repeat(n))
    return model(*args).reshape(n, m)


def point_groups(n, delta, seed=20261214):
    rng = np.random.default_rng(seed)
    groups = {}
    p = .1 + .8 * rng.random((n, 3))
    # Stay away from the material interface for the bulk chain-rule check.
    for axis in range(3):
        near = np.abs(p[:, axis] - .5) < .01
        p[near, axis] += np.where(p[near, axis] < .5, -.011, .011)
    groups['bulk'] = p
    for name, axis, boundary in (('reflective_layer', 0, 0.), ('vacuum_layer', 0, 1.)):
        p = .1 + .8 * rng.random((n, 3))
        d = .005 + (.8 * delta - .005) * rng.random(n)
        p[:, axis] = boundary + d if boundary == 0 else boundary - d
        groups[name] = p
    p = .1 + .8 * rng.random((n, 3))
    p[:, 0] = .005 + (.8 * delta - .005) * rng.random(n)
    p[:, 1] = 1. - (.005 + (.8 * delta - .005) * rng.random(n))
    groups['reflective_vacuum_overlap'] = p
    p = .1 + .8 * rng.random((n, 3))
    p[:, 0] = .5 + rng.choice((-1., 1.), n) * (.001 + .009 * rng.random(n))
    groups['near_material_interface'] = p
    return groups


def metrics(ad, fd):
    difference = fd - ad
    denominator = np.linalg.norm(ad)
    return dict(
        ad_rms=float(np.sqrt(np.mean(ad ** 2))), fd_rms=float(np.sqrt(np.mean(fd ** 2))),
        difference_rms=float(np.sqrt(np.mean(difference ** 2))),
        difference_max_abs=float(np.max(np.abs(difference))),
        relative_l2=float(np.linalg.norm(difference) / denominator) if denominator > 1e-30 else None,
        ad_max_abs=float(np.max(np.abs(ad))), fd_max_abs=float(np.max(np.abs(fd))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--gpu', type=int)
    ap.add_argument('--points', type=int, default=32)
    args_cli = ap.parse_args()
    device = torch.device(f'cuda:{args_cli.gpu}' if args_cli.gpu is not None else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    ckpt = torch.load(args_cli.checkpoint, map_location='cpu')
    a = ckpt['args']
    model = HardInterfaceNet3D(
        x_end=a['x_end'], y_end=a['y_end'], z_end=a['z_end'],
        interfaces_x=a['interfaces_x'], interfaces_y=a['interfaces_y'], interfaces_z=a['interfaces_z'],
        bc_left=a['bc_left'], bc_right=a['bc_right'], bc_bottom=a['bc_bottom'],
        bc_top=a['bc_top'], bc_front=a['bc_front'], bc_back=a['bc_back'],
        sigma_t=a['sigma_t'], sigma_s=a['sigma_s'], nu_sigma_f=a['nu_sigma_f'],
        delta=a['delta'], fourier_dim=a['fourier_dim'], n_hidden=a['n_hidden'],
        n_layers=a['n_layers'], sigma=a['fourier_sigma'], vacuum_mode=a['vacuum_mode'],
        use_checkpoint=False, vacuum_indicator=a.get('vacuum_indicator', 'sigmoid'),
        vacuum_form=a.get('vacuum_form', 'additive')).to(device=device, dtype=torch.float64).eval()
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    dirs = np.stack(generate_level_symmetric_3d_np(a['sn_order'])[:3], axis=1)
    directions = torch.as_tensor(dirs, dtype=torch.float64, device=device)
    result = dict(checkpoint=str(args_cli.checkpoint.resolve()), precision='float64',
                  method='Central finite differences of the complete corrected network, including all Hermite weights and direction folding.',
                  direction_count=len(dirs), groups={})
    for name, points_np in point_groups(args_cli.points, float(a['delta'])).items():
        base = torch.as_tensor(points_np, dtype=torch.float64, device=device)
        p = base.clone().requires_grad_(True)
        psi = evaluate(model, p, directions)
        # psi.sum() collapses the angular dimension, so its gradient has only
        # shape (n_points, 3).  Differentiate each discrete direction separately
        # to retain the full (n_points, n_directions, 3) derivative tensor.
        ad = np.empty((len(base), len(dirs), 3))
        for j in range(len(dirs)):
            gradient = torch.autograd.grad(
                psi[:, j].sum(), p, retain_graph=(j + 1 < len(dirs)),
                create_graph=False)[0]
            ad[:, j, :] = gradient.detach().cpu().numpy()
        group = {'ad_stream_rms': float(np.sqrt(np.mean(np.sum(ad * dirs[None, :, :], axis=2) ** 2))),
                 'steps': {}}
        for h in (1e-3, 1e-4, 1e-5):
            fd = np.empty_like(ad)
            with torch.no_grad():
                for axis in range(3):
                    plus = base.clone(); minus = base.clone()
                    plus[:, axis] += h; minus[:, axis] -= h
                    fd[:, :, axis] = ((evaluate(model, plus, directions) -
                                       evaluate(model, minus, directions)) / (2 * h)).cpu().numpy()
            group['steps'][str(h)] = {
                'per_axis': {axis_name: metrics(ad[:, :, axis], fd[:, :, axis])
                             for axis, axis_name in enumerate('xyz')},
                'stream': metrics(np.sum(ad * dirs[None, :, :], axis=2),
                                  np.sum(fd * dirs[None, :, :], axis=2))}
        result['groups'][name] = group
        print(name, {h: v['stream']['relative_l2'] for h, v in group['steps'].items()}, flush=True)
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    args_cli.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Wrote', args_cli.output, flush=True)


if __name__ == '__main__':
    main()
