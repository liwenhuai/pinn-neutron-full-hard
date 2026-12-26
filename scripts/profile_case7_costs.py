#!/usr/bin/env python3
"""Measure CASE7 network FLOPs and estimate explicit angular-input counts."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'case7_training'))
from net3d_8region import HardInterfaceNet3D, SoftInterfaceNet3D
from train_3d_8region import generate_level_symmetric_3d_np


def common():
    return dict(x_end=1., y_end=1., z_end=1., interfaces_x=[.5], interfaces_y=[.5], interfaces_z=[.5],
                sigma_t=[1., .8, .8, 1., .8, 1., 1., .8], sigma_s=[.7, .75, .75, .7, .75, .7, .7, .75],
                nu_sigma_f=[.8, 0., 0., .8, 0., .8, .8, 0.], fourier_dim=64, n_layers=3)


def make_model(arm):
    c = common()
    if arm.startswith('soft'):
        width = 484 if arm == 'soft_wide_matched' else 256
        return SoftInterfaceNet3D(x_end=1., y_end=1., z_end=1.,
                                  interfaces_x=c['interfaces_x'], interfaces_y=c['interfaces_y'],
                                  interfaces_z=c['interfaces_z'], n_hidden=width, fourier_dim=64,
                                  n_layers=3, use_checkpoint=True)
    opts = dict(bc_left='R', bc_right='V', bc_bottom='R', bc_top='V', bc_front='R', bc_back='V',
                n_hidden=256, vacuum_mode='ie', vacuum_indicator='sigmoid', vacuum_form='additive',
                use_checkpoint=True)
    if arm == 'hard_char_original':
        opts['vacuum_mode'] = 'char'
    elif arm == 'hard_ie_discrete_additive':
        opts['vacuum_indicator'] = 'discrete'
    elif arm == 'hard_ie_discrete_multiplicative':
        opts.update(vacuum_indicator='discrete', vacuum_form='multiplicative')
    elif arm == 'hard_ie_narrow_matched':
        opts['n_hidden'] = 132
    return HardInterfaceNet3D(x_end=1., y_end=1., z_end=1., interfaces_x=[.5], interfaces_y=[.5],
                              interfaces_z=[.5], sigma_t=c['sigma_t'], sigma_s=c['sigma_s'],
                              nu_sigma_f=c['nu_sigma_f'], fourier_dim=64, n_layers=3, **opts)


def profile(model, dirs, n_points, device):
    network_eval_count = 0
    if hasattr(model, '_forward_cell_batched'):
        original_cell = model._forward_cell_batched
        def counted_cell(nids, x, *args):
            nonlocal network_eval_count
            network_eval_count += len(nids) * x.numel()
            return original_cell(nids, x, *args)
        model._forward_cell_batched = counted_cell
    # Generate identical spatial samples on CPU and GPU so counted evaluations
    # and FLOPs are comparable across devices.
    gen = torch.Generator(device='cpu').manual_seed(7712)
    p = torch.rand((n_points, 3), generator=gen, device='cpu').to(device)
    m = len(dirs)
    d = torch.as_tensor(dirs, dtype=torch.float32, device=device)
    inputs = (p[:, 0].repeat_interleave(m), p[:, 1].repeat_interleave(m), p[:, 2].repeat_interleave(m),
              d[:, 0].repeat(n_points), d[:, 1].repeat(n_points), d[:, 2].repeat(n_points))
    model.eval()
    network_eval_count = 0
    with torch.no_grad():
        counter = FlopCounterMode(display=False)
        with counter:
            model(*inputs)
        inference = sum(counter.flop_counts['Global'].values())
    inference_network_evals = network_eval_count if hasattr(model, '_forward_cell_batched') else 8 * n_points * len(dirs)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(5):
                model(*inputs)
        torch.cuda.synchronize(device)
        inference_ms = (time.perf_counter() - t0) / 5 * 1000
        inference_mib = torch.cuda.max_memory_allocated(device) / 2**20
    else:
        inference_ms = None
        inference_mib = None

    model.train()
    x, y, z, mx, my, mz = (v.detach().clone() for v in inputs)
    # Non-leaf differentiable coordinates avoid a FlopCounterMode limitation
    # with autograd.grad on leaf nodes; repeat_interleave is non-leaf in training.
    x = x.requires_grad_(True) * 1.0
    y = y.requires_grad_(True) * 1.0
    z = z.requires_grad_(True) * 1.0
    network_eval_count = 0
    counter = FlopCounterMode(display=False)
    with counter:
        psi = model(x, y, z, mx, my, mz)
        dx, dy, dz = torch.autograd.grad(psi, (x, y, z), grad_outputs=torch.ones_like(psi), create_graph=True)
        residual = mx * dx + my * dy + mz * dz + psi
        loss = residual.square().mean()
        loss.backward()
    training = sum(counter.flop_counts['Global'].values())
    training_network_evals = network_eval_count if hasattr(model, '_forward_cell_batched') else 8 * n_points * len(dirs)
    if hasattr(model, '_forward_cell_batched'):
        # Break the model -> wrapper -> bound-method -> model reference cycle.
        model._forward_cell_batched = original_cell
    return dict(n_spatial_points=n_points, n_directions=m, angular_inputs=n_points * m,
                inference_single_network_evaluations=int(inference_network_evals),
                inference_single_network_evaluations_per_angular_input=float(inference_network_evals / (n_points * m)),
                pde_single_network_forward_evaluations=int(training_network_evals),
                inference_flops=int(inference), inference_flops_per_angular_input=float(inference / (n_points * m)),
                pde_derivative_backward_flops=int(training),
                pde_derivative_backward_flops_per_angular_input=float(training / (n_points * m)),
                inference_mean_ms_over_5=inference_ms, inference_peak_allocated_mib=inference_mib)


def run_isolated(args):
    """Measure each architecture in a fresh process and merge the raw records."""
    if args.arm:
        raise ValueError('--isolate must launch the full arm set; omit --arm.')
    arms = ('hard_ie_original', 'hard_char_original', 'hard_ie_discrete_additive',
            'hard_ie_discrete_multiplicative', 'soft_original', 'soft_wide_matched',
            'hard_ie_narrow_matched')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    parts = args.output.parent / f'{args.output.stem}_parts'
    parts.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        cmd = [sys.executable, str(Path(__file__).resolve()), '--arm', arm,
               '--points', str(args.points), '--outer', str(args.outer),
               '--inner', str(args.inner), '--n-interior', str(args.n_interior),
               '--nbc', str(args.nbc), '--leak-samples', str(args.leak_samples),
               '--output', str(parts / f'{arm}.json')]
        if args.gpu is not None:
            cmd.extend(('--gpu', str(args.gpu)))
        subprocess.run(cmd, check=True)
    records = [json.loads((parts / f'{arm}.json').read_text(encoding='utf-8')) for arm in arms]
    merged = {key: value for key, value in records[0].items() if key != 'arms'}
    merged['arms'] = {arm: record['arms'][arm] for arm, record in zip(arms, records)}
    merged['process_isolation'] = 'Each architecture was measured in a fresh Python process.'
    merged['timing_caveat'] = ('Inference timing is five calls after one counted call. Any co-resident '
                               'GPU workload affects wall time and must be absent for final timing.')
    args.output.write_text(json.dumps(merged, indent=2), encoding='utf-8')
    print('Wrote isolated profile', args.output, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int)
    ap.add_argument('--isolate', action='store_true',
                    help='Run every model in a separate process, then merge the measurements.')
    ap.add_argument('--arm', choices=('hard_ie_original', 'hard_char_original', 'hard_ie_discrete_additive',
                                      'hard_ie_discrete_multiplicative', 'soft_original',
                                      'soft_wide_matched', 'hard_ie_narrow_matched'),
                    help='Measure one model in a fresh process for uncontaminated memory statistics.')
    ap.add_argument('--points', type=int, default=8)
    ap.add_argument('--outer', type=int, default=5)
    ap.add_argument('--inner', type=int, default=200)
    ap.add_argument('--n-interior', type=int, default=1000)
    ap.add_argument('--nbc', type=int, default=100)
    ap.add_argument('--leak-samples', type=int, default=10000)
    ap.add_argument('--output', type=Path, default=ROOT / 'results' / 'analysis' / 'case7_flops.json')
    args = ap.parse_args()
    if args.isolate:
        run_isolated(args)
        return
    device = torch.device(f'cuda:{args.gpu}' if args.gpu is not None else 'cpu')
    if args.gpu is not None:
        torch.cuda.set_device(device)
    dirs = np.stack(generate_level_symmetric_3d_np(4)[:3], axis=1)
    arms = ((args.arm,) if args.arm else
            ('hard_ie_original', 'hard_char_original', 'hard_ie_discrete_additive',
             'hard_ie_discrete_multiplicative', 'soft_original', 'soft_wide_matched', 'hard_ie_narrow_matched'))
    result = dict(device=str(device), gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                  torch_version=torch.__version__, gradient_checkpointing=True, protocol=dict(outer=args.outer, inner=args.inner,
                  n_interior=args.n_interior, nbc=args.nbc, leak_samples=args.leak_samples),
                  caveat='FlopCounterMode reports registered matrix/elementwise FLOPs; unsupported transcendental and indexing operations may be excluded. Counts are for one representative batch and are scaled linearly for estimates.',
                  arms={})
    for arm in arms:
        model = make_model(arm).to(device)
        record = profile(model, dirs, args.points, device)
        n_angles = len(dirs)
        pde_inputs = args.outer * args.inner * args.n_interior * n_angles
        record['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        record['pde_angular_input_count'] = pde_inputs
        record['outer_scalar_grid_angular_input_count'] = args.outer * 30**3 * n_angles
        record['final_output_angular_input_count'] = 50**3 * n_angles
        record['leakage_outgoing_angular_input_count_per_outer_exact'] = 3 * args.leak_samples * n_angles // 2
        record['estimated_pde_training_tflops'] = record['pde_derivative_backward_flops_per_angular_input'] * pde_inputs / 1e12
        if arm.startswith('soft'):
            # Six BC faces plus two-sided interface samples on three interfaces;
            # three reflective BC faces require original and mirrored evaluations.
            aux_per_epoch = (3 * args.nbc + 2 * 3 * args.nbc + 2 * 3 * args.nbc) * n_angles
            record['soft_aux_angular_input_count'] = args.outer * args.inner * aux_per_epoch
        result['arms'][arm] = record
        print(arm, 'params', record['trainable_parameters'], 'inference FLOPs/input',
              record['inference_flops_per_angular_input'], 'PDE+backward FLOPs/input',
              record['pde_derivative_backward_flops_per_angular_input'], flush=True)
        del model
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Wrote', args.output, flush=True)


if __name__ == '__main__':
    main()
