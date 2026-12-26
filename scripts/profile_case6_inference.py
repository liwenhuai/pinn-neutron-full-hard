#!/usr/bin/env python3
"""Measure full-reference-grid inference for one completed CASE6 checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'case6_inverse'))
from net2d_4region import HardInterfaceNet2D
from inverse_2d_4region import generate_standard_sn_angles_2d_np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--gpu', type=int, default=2)
    ap.add_argument('--chunk-points', type=int, default=128)
    ap.add_argument('--repeats', type=int, default=3)
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    run = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
    a = run['args']
    checkpoints = sorted(run_dir.glob('inverse_ckpt_epoch_*.pt'),
                         key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    if not checkpoints:
        raise FileNotFoundError(f'No checkpoint in {run_dir}')
    checkpoint_path = checkpoints[-1]
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    if int(run['args']['epochs']) != int(checkpoint_path.stem.rsplit('_', 1)[1]):
        raise RuntimeError('Run budget and latest checkpoint filename differ')
    if int(ckpt['epoch']) + 1 != int(run['args']['epochs']):
        raise RuntimeError('The latest checkpoint is not the completed final state')

    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)
    model = HardInterfaceNet2D(
        x_end=a['x_end'], y_end=a['y_end'], interfaces_x=a['interfaces_x'],
        interfaces_y=a['interfaces_y'], bc_left=a['bc_left'], bc_right=a['bc_right'],
        bc_bottom=a['bc_bottom'], bc_top=a['bc_top'], sigma_t=a['sigma_t'],
        sigma_s=a['sigma_s'], nu_sigma_f=a['nu_sigma_f'], bc_mode=a['bc_mode'],
        delta=a['delta'], fourier_dim=a['fourier_dim'], n_hidden=a['n_hidden'],
        n_layers=a['n_layers'], sigma=a['fourier_sigma'],
        use_checkpoint=False, vacuum_mode=a['vacuum_mode']).to(device).eval()
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model_parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if model_parameter_count != int(run['trainable_parameters']):
        raise RuntimeError('Checkpoint and run parameter counts differ')

    with np.load(a['ref_path']) as ref:
        x_np, y_np = np.asarray(ref['x']), np.asarray(ref['y'])
    mx_np, my_np, w_np, _ = generate_standard_sn_angles_2d_np(a['sn_order'])
    X, Y = np.meshgrid(x_np, y_np, indexing='ij')
    points = np.column_stack((X.ravel(), Y.ravel()))
    mx = torch.as_tensor(mx_np, dtype=torch.float32, device=device)
    my = torch.as_tensor(my_np, dtype=torch.float32, device=device)
    weights = torch.as_tensor(w_np, dtype=torch.float32, device=device)
    n_dirs = len(weights)

    def evaluate_chunk(chunk):
        p = torch.as_tensor(chunk, dtype=torch.float32, device=device)
        n = len(p)
        psi = model(p[:, 0].repeat_interleave(n_dirs), p[:, 1].repeat_interleave(n_dirs),
                    mx.repeat(n), my.repeat(n)).reshape(n, n_dirs)
        return torch.sum(psi * weights, dim=1)

    with torch.no_grad():
        warmup = evaluate_chunk(points[:args.chunk_points])
        if not bool(torch.isfinite(warmup).all()):
            raise RuntimeError('Non-finite warmup flux')
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        elapsed = []
        for _ in range(args.repeats):
            output = torch.empty(len(points), dtype=torch.float32, device=device)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for first in range(0, len(points), args.chunk_points):
                output[first:first + args.chunk_points] = evaluate_chunk(
                    points[first:first + args.chunk_points])
            torch.cuda.synchronize(device)
            elapsed.append(time.perf_counter() - start)
            if not bool(torch.isfinite(output).all()):
                raise RuntimeError('Non-finite full-grid flux')
    angular_inputs = len(points) * n_dirs
    result = dict(
        run_dir=str(run_dir), checkpoint=str(checkpoint_path), checkpoint_epoch_zero_based=int(ckpt['epoch']),
        gpu_name=torch.cuda.get_device_name(device), torch_version=torch.__version__,
        reference_grid_shape=[len(x_np), len(y_np)], spatial_points=len(points),
        directions=n_dirs, angular_inputs_per_full_inference=angular_inputs,
        chunk_points=args.chunk_points, repeats=args.repeats,
        full_grid_seconds=elapsed, mean_full_grid_seconds=float(np.mean(elapsed)),
        std_full_grid_seconds=float(np.std(elapsed, ddof=1)) if len(elapsed) > 1 else 0.0,
        mean_milliseconds_per_angular_input=float(np.mean(elapsed) / angular_inputs * 1000),
        peak_allocated_mib=float(torch.cuda.max_memory_allocated(device) / 2**20),
        model_trainable_parameters=model_parameter_count,
        inferred_physical_parameters=len(run['infer_regions']),
        total_trainable_parameters=model_parameter_count + len(run['infer_regions']),
        training_wall_seconds_including_resume=float(run['wall_seconds']),
        training_peak_allocated_mib=float(run['peak_gpu_allocated_mib']),
        note='Full-grid inference includes angular-to-scalar reduction; timing excludes file input/output and model loading.')
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
