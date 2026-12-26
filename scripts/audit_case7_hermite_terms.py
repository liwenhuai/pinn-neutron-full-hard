#!/usr/bin/env python3
"""Isolate Hermite-weight derivative terms in single-face CASE7 layers."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'case7_training'))
sys.path.insert(0, str(ROOT / 'scripts'))
from net3d_8region import HardInterfaceNet3D
from train_3d_8region import generate_level_symmetric_3d_np
from audit_case7_derivatives import evaluate, point_groups


def flat_inputs(points, directions):
    n, m = len(points), len(directions)
    return (points[:, 0].repeat_interleave(m), points[:, 1].repeat_interleave(m),
            points[:, 2].repeat_interleave(m), directions[:, 0].repeat(n),
            directions[:, 1].repeat(n), directions[:, 2].repeat(n))


def rms(value):
    return float(np.sqrt(np.mean(value ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--points', type=int, default=128)
    args_cli = ap.parse_args()
    device = torch.device(f'cuda:{args_cli.gpu}')
    torch.cuda.set_device(device)
    ckpt = torch.load(args_cli.checkpoint, map_location='cpu')
    a = ckpt['args']
    if a.get('vacuum_form', 'additive') != 'additive' or a['vacuum_mode'] != 'ie':
        raise ValueError('This decomposition currently audits the historical additive IE checkpoint.')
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
    weights = generate_level_symmetric_3d_np(a['sn_order'])[3]
    directions = torch.as_tensor(dirs, dtype=torch.float64, device=device)
    k_eff = float(ckpt['k_eff'])
    result = dict(checkpoint=str(args_cli.checkpoint.resolve()), precision='float64', k_eff=k_eff,
                  groups={},
                  interpretation=('The weight derivative is a required part of Omega.grad(psi), not a coding '
                                  'artifact. The residual excluding this term is diagnostic only and is not '
                                  'an alternative transport equation.'))
    groups = point_groups(args_cli.points, float(a['delta']))
    for name in ('reflective_layer', 'vacuum_layer'):
        points_np = groups[name]
        base = torch.as_tensor(points_np, dtype=torch.float64, device=device)
        p = base.clone().requires_grad_(True)
        psi = evaluate(model, p, directions)
        ad = np.empty((len(base), len(dirs), 3))
        for j in range(len(dirs)):
            gradient = torch.autograd.grad(psi[:, j].sum(), p,
                                           retain_graph=True, create_graph=False)[0]
            ad[:, j, :] = gradient.detach().cpu().numpy()

        x = p[:, 0]
        if name == 'reflective_layer':
            weight = torch.where(x < model.delta, model._hermite_weight(x, 'left'), torch.zeros_like(x))
            free_args = flat_inputs(p, directions)
            original = model._apply_vacuum(model._forward_node_interp(*free_args), *free_args).reshape(len(base), len(dirs))
            flipped_dirs = directions.clone()
            flipped_dirs[:, 0] = torch.abs(flipped_dirs[:, 0])
            flip_args = flat_inputs(p, flipped_dirs)
            flipped = model._apply_vacuum(model._forward_node_interp(*flip_args), *flip_args).reshape(len(base), len(dirs))
            reconstructed = (1 - weight[:, None]) * original + weight[:, None] * flipped
            bracket = flipped - original
        else:
            weight = model._hermite_weight(x, 'right')
            free_args = flat_inputs(p, directions)
            original = model._forward_node_interp(*free_args).reshape(len(base), len(dirs))
            boundary_points = p.clone()
            boundary_points[:, 0] = model.x_end
            boundary_args = flat_inputs(boundary_points, directions)
            boundary = model._forward_node_interp(*boundary_args).reshape(len(base), len(dirs))
            indicator = model._incoming_indicator(directions[:, 0])[None, :]
            reconstructed = original - weight[:, None] * indicator * boundary
            bracket = -indicator * boundary
        weight_gradient = torch.autograd.grad(weight.sum(), p, retain_graph=True, create_graph=False)[0][:, 0]
        weight_stream_t = (directions[:, 0][None, :] * weight_gradient[:, None] * bracket)
        reconstruction_error = float((reconstructed - psi).abs().max().detach().cpu())

        psi_np = psi.detach().cpu().numpy()
        weight_stream = weight_stream_t.detach().cpu().numpy()
        stream = np.sum(ad * dirs[None, :, :], axis=2)
        phi = np.sum(psi_np * weights[None, :], axis=1)
        xyz = points_np
        reg = ((xyz >= .5).astype(int) * np.array([4, 2, 1])).sum(axis=1)
        st = np.asarray(a['sigma_t'])[reg][:, None]
        ss = np.asarray(a['sigma_s'])[reg]
        nf = np.asarray(a['nu_sigma_f'])[reg]
        source = (ss + nf / k_eff)[:, None] * phi[:, None] / (4 * np.pi)
        residual = stream + st * psi_np - source
        residual_without_weight = residual - weight_stream
        source_rms = rms(source)
        result['groups'][name] = dict(
            points=len(base), directions=len(dirs), reconstruction_max_abs=reconstruction_error,
            weight_derivative_rms=rms(weight_gradient.detach().cpu().numpy()),
            weight_stream_rms=rms(weight_stream),
            full_stream_rms=rms(stream),
            weight_stream_to_full_stream_l2=float(np.linalg.norm(weight_stream) / np.linalg.norm(stream)),
            residual_rms=rms(residual), residual_to_source_rms=rms(residual) / source_rms,
            residual_without_weight_rms=rms(residual_without_weight),
            residual_without_weight_to_source_rms=rms(residual_without_weight) / source_rms,
            source_rms=source_rms,
            weight_stream_max_abs=float(np.abs(weight_stream).max()),
            residual_max_abs=float(np.abs(residual).max()))
        print(name, json.dumps(result['groups'][name], indent=2), flush=True)
    groups_out = result['groups']
    result['reflective_to_vacuum_weight_stream_rms_ratio'] = (
        groups_out['reflective_layer']['weight_stream_rms'] / groups_out['vacuum_layer']['weight_stream_rms'])
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    args_cli.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Wrote', args_cli.output, flush=True)


if __name__ == '__main__':
    main()
