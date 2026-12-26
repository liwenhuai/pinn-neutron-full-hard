#!/usr/bin/env python3
"""Independent physical and statistical analysis of controlled CASE7 runs."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t as student_t

from analyze_existing_case7 import transport_metrics, checkpoint_digest

ROOT = Path(__file__).resolve().parents[1]


def finite_values(records, key):
    return np.asarray([r[key] for r in records if key in r and np.isfinite(r[key])], dtype=float)


def describe(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if not n:
        return dict(n=0)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    half = float(student_t.ppf(.975, n - 1) * std / math.sqrt(n)) if n > 1 else None
    return dict(n=n, mean=mean, sample_std=std, min=float(values.min()), max=float(values.max()),
                t95_halfwidth=half, t95_lower=mean - half if half is not None else None,
                t95_upper=mean + half if half is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-roots', type=Path, nargs='+', default=[
        ROOT / 'results' / 'case7_controlled20', ROOT / 'results' / 'case7_source_structure',
        ROOT / 'results' / 'case7_optimization20'])
    ap.add_argument('--output', type=Path, default=ROOT / 'results' / 'analysis' / 'case7_controlled_metrics')
    ap.add_argument('--reference', type=Path,
                    default=ROOT / 'reference_update_20261226' / 'case7_final' / 'case7_openmc_reference.npz')
    ap.add_argument('--surface-replicates', type=int, default=200)
    args = ap.parse_args()
    with np.load(args.reference) as ref:
        reference = {key: ref[key] for key in ('x', 'y', 'z', 'phi', 'k_eff')}
    reference_k = float(reference['k_eff'])
    # Checkpoint tensors are unchanged by a reference-only reanalysis. Preserve
    # their previously verified state digests when the lightweight analysis
    # environment does not include PyTorch; never install training dependencies.
    previous_checkpoint_hashes = {}
    previous_path = args.output.with_suffix('.json')
    if previous_path.is_file():
        previous = json.loads(previous_path.read_text(encoding='utf-8'))
        previous_checkpoint_hashes = {r['name']: r.get('checkpoint_state_sha256', '')
                                      for r in previous.get('records', [])}
    records = []
    for run_root in args.run_roots:
        if not run_root.exists():
            continue
        for output in sorted(run_root.glob('*/output.npz')):
            directory = output.parent
            run_file = directory / 'run.json'
            if not run_file.exists():
                print('Skip incomplete run without run.json:', directory, flush=True)
                continue
            run = json.loads(run_file.read_text(encoding='utf-8'))
            run_args = run.get('args', {})
            tag = run_args.get('run_tag', directory.name)
            arm = tag.rsplit('_seed', 1)[0] if '_seed' in tag else tag
            surface_samples = int(run_args.get('n_leak_sample', 10000))
            with np.load(output) as data:
                record = dict(name=directory.name, path=str(directory), run_root=run_root.name,
                              arm=arm, seed=int(run_args.get('seed', -1)),
                              wall_seconds=float(run.get('wall_seconds', np.nan)),
                              trainable_parameters=int(run.get('trainable_parameters', -1)),
                              peak_gpu_allocated_mib=float(run.get('peak_gpu_allocated_mib_rank0', np.nan)),
                              gpu_name=run.get('gpu_name', ''),
                              n_interior=int(run_args.get('n_interior', -1)),
                              n_bc_per_face=int(run_args.get('n_bc_per_face', -1)),
                              inner_epochs=int(run_args.get('inner_epochs', -1)),
                              n_outer_iters=int(run_args.get('n_outer_iters', -1)),
                              completed_outer_iterations=int(run.get('completed_outer_iterations', -1)),
                              surface_samples_per_face=surface_samples)
                record.update(transport_metrics(data, reference, surface_samples=surface_samples,
                                                surface_replicates=args.surface_replicates))
            record['absolute_k_relative_error'] = abs(record['k_eff'] - reference_k) / reference_k
            record['nonfinite_output'] = not np.isfinite(record['k_eff'])
            record['k_error_over_10pct'] = record['absolute_k_relative_error'] > .1
            record['flux_l2_over_1'] = record['normalized_flux_relative_l2'] > 1.
            checkpoints = list(directory.glob('*final_ckpt.pt'))
            try:
                record['checkpoint_state_sha256'] = checkpoint_digest(checkpoints[0])[0] if checkpoints else ''
            except ModuleNotFoundError as exc:
                if exc.name != 'torch' or directory.name not in previous_checkpoint_hashes:
                    raise
                record['checkpoint_state_sha256'] = previous_checkpoint_hashes[directory.name]
            history_files = sorted(directory.glob('*outer_history.npz'), key=lambda p: ('SN' not in p.name, p.name))
            if history_files:
                with np.load(history_files[0]) as hist:
                    history = {key: hist[key].tolist() for key in hist.files}
                if 'k_new' in history:
                    history['k_new_error_pcm'] = [(k - reference_k) / reference_k * 1e5 for k in history['k_new']]
                record['outer_history'] = history
            records.append(record)
            print(directory.name, 'k=', record['k_eff'], 'flux_l2=', record['normalized_flux_relative_l2'], flush=True)

    summaries = {}
    for arm in sorted({r['arm'] for r in records}):
        group = [r for r in records if r['arm'] == arm]
        metrics = {}
        for key in ('k_eff', 'absolute_k_relative_error', 'k_error_pcm', 'normalized_flux_relative_l2',
                    'angular_residual_relative_l2', 'relative_balance_residual', 'balance_abs_gap',
                    'angular_flux_min', 'angular_negative_fraction', 'wall_seconds',
                    'peak_gpu_allocated_mib', 'trainable_parameters'):
            values = finite_values(group, key)
            if len(values):
                metrics[key] = describe(values)
        summaries[arm] = dict(
            runs=len(group), seeds=sorted(r['seed'] for r in group),
            nonfinite_count=sum(r['nonfinite_output'] for r in group),
            zero_flux_count=sum(bool(r.get('zero_flux', False)) for r in group),
            k_error_over_10pct_count=sum(r['k_error_over_10pct'] for r in group),
            flux_l2_over_1_count=sum(r['flux_l2_over_1'] for r in group), metrics=metrics)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(
        reference=dict(path=str(args.reference), k_eff=reference_k),
        interval_note='95% intervals use the Student t distribution and are only descriptive with two or three seeds.',
        diagnostic_note='PDE residuals use second-order finite differences on the saved grid; final-flux values are not clipped.',
        records=records, summaries=summaries)
    args.output.with_suffix('.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    fields = ['name', 'run_root', 'arm', 'seed', 'k_eff', 'absolute_k_relative_error', 'k_error_pcm',
              'normalized_flux_relative_l2', 'angular_residual_relative_l2', 'k_balance',
              'balance_abs_gap', 'relative_balance_residual', 'angular_flux_min', 'angular_negative_fraction',
              'wall_seconds', 'peak_gpu_allocated_mib', 'trainable_parameters', 'n_interior',
              'n_bc_per_face', 'inner_epochs', 'n_outer_iters', 'completed_outer_iterations',
              'surface_samples_per_face', 'nonfinite_output', 'zero_flux', 'k_error_over_10pct', 'flux_l2_over_1',
              'checkpoint_state_sha256', 'path']
    with args.output.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in fields})
    print('Analyzed', len(records), 'complete runs. Wrote', args.output.with_suffix('.json'), flush=True)


if __name__ == '__main__':
    main()
