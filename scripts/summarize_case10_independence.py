#!/usr/bin/env python3
"""Optionally audit and then summarize the independent CASE10 seed matrices."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT.parent / 'CASE10'
SIX = CASE / 'results' / 'six_vacuum'
PYTHON = ROOT.parent / '.venv-cu118' / 'Scripts' / 'python.exe'
T_CRIT_DF2 = 4.302652729911275


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def training_elapsed(directory):
    """Sum all night/power-recovery segments, with explicit wall-time fallbacks."""
    completion = read(directory / 'completion.json')
    night_path = directory / 'night_state.json'
    power_path = directory / 'local_power_recovery.json'
    if not night_path.exists() and not power_path.exists():
        return {'seconds': completion['elapsed_training_seconds'],
                'basis': 'completion_elapsed_training_seconds',
                'segment_count': 0, 'uses_wall_clock_approximation': False}
    source = read(night_path if night_path.exists() else power_path)
    segments = source.get('segments', [])
    if not segments:
        raise ValueError(f'Segmented run has no timing segments: {directory}')
    total, approximate = 0.0, False
    for segment in segments:
        value = segment.get('training_elapsed_seconds')
        if value is None:
            value = segment.get('active_wall_seconds')
            approximate = True
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f'Missing finite segment timing in {directory}')
        total += float(value)
    return {'seconds': total,
            'basis': ('mixed_segment_training_and_active_wall_seconds' if approximate else
                      'sum_of_segment_training_elapsed_seconds'),
            'segment_count': len(segments), 'uses_wall_clock_approximation': approximate}


def run_physics(family, gpu):
    arms = ('integral', 'differential') if family == 'small' else ('global', 'rod')
    refs = ([SIX / 'small_5x5x6_critical_20260918' / name for name in
             ('fine_s4_40x40x48.npz', 'fine_s4_s4_80x80x96.npz', 'fine_s4_s4_160x160x192.npz')]
            if family == 'small' else
            [SIX / f'reference_6V_s4_{n}x{n}x{z}.npz' for n, z in
             ((120, 128), (240, 256), (480, 512))])
    subprocess.run([str(PYTHON), str(ROOT / 'scripts' / 'audit_case10_independence.py'),
                    '--family', family, '--require-complete'], cwd=ROOT, check=True)
    for seed in (1, 2, 3):
        for arm in arms:
            if family == 'small':
                directory = SIX / f'e2_true_s{seed}' / f'e2_objective_{arm}_s{seed}'
                checkpoint = directory / 'outer_150.pt'
            else:
                directory = SIX / 'large_independent_20261214' / f'large_s{seed}_{arm}'
                checkpoint = directory / 'outer_200.pt'
            output = directory / 'unified_physics.json'
            if output.exists() and read(output).get('status') == 'completed':
                print(f'[skip-audit] {directory}', flush=True)
                continue
            command = [str(PYTHON), '-u', str(CASE / 'revision_physics_audit.py'),
                       '--ckpt', str(checkpoint), '--out', str(output)]
            for ref in refs:
                command += ['--ref', str(ref)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1')
            with (directory / 'unified_physics.log').open('w', encoding='utf-8') as log:
                subprocess.run(command, cwd=CASE, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            if read(output).get('status') != 'completed':
                raise RuntimeError(f'Audit did not complete: {output}')


def summarize(family):
    arms = ('integral', 'differential') if family == 'small' else ('global', 'rod')
    independence = read(ROOT / 'results' / 'analysis' / f'case10_{family}_independence_audit.json')
    if independence['status'] != 'pass' or independence['verified_complete_runs'] != 6:
        raise RuntimeError(f'Incomplete or failed independence audit: {independence["status"]}')
    rows = []
    for seed in (1, 2, 3):
        for arm in arms:
            if family == 'small':
                directory = SIX / f'e2_true_s{seed}' / f'e2_objective_{arm}_s{seed}'
            else:
                directory = SIX / 'large_independent_20261214' / f'large_s{seed}_{arm}'
            audit = read(directory / 'unified_physics.json')
            if audit.get('status') != 'completed' or len(audit.get('fields', [])) != 3:
                raise RuntimeError(f'Missing complete three-reference physics audit: {directory}')
            field = audit['fields'][-1]
            balance = audit['quadrature'][-1]
            timing = training_elapsed(directory)
            row = {
                'seed_index': seed, 'arm': arm, 'k_eff': audit['k'], 'k_ref': field['k_ref'],
                'k_relative_error': audit['k'] / field['k_ref'] - 1,
                'global_relative_l2': field['stratified_global_relative_L2'],
                'rod_relative_l2': field['by_material']['ROD']['relative_L2'],
                'rod_residual_rms_common_k': audit['residual']['by_material']['ROD']['rms_common_k'],
                'global_signed_balance_defect': balance['signed_global_defect'],
                'global_symmetric_balance_defect': balance['symmetric_global_defect'],
                'rod_signed_balance_defect': balance['by_material']['ROD']['signed_defect'],
                'rod_symmetric_balance_defect': balance['by_material']['ROD']['symmetric_relative_defect'],
                'negative_angular_volume_fraction': audit['residual']['negative_angular_volume_fraction'],
                'incoming_angular_max': balance['incoming_angular_max'],
                'sum_cell_vs_boundary_leakage_difference': balance['sum_cell_vs_boundary_leakage_difference'],
                'elapsed_training_seconds': timing['seconds'],
                'elapsed_training_seconds_basis': timing['basis'],
                'night_segment_count': timing['segment_count'],
                'timing_uses_wall_clock_approximation': timing['uses_wall_clock_approximation'],
                'run_dir': str(directory), 'checkpoint_sha256': audit['checkpoint_sha256'],
            }
            for material, values in field['by_material'].items():
                row[f'{material}_relative_l2'] = values['relative_L2']
            for material, values in audit['residual']['by_material'].items():
                row[f'{material}_residual_rms_common_k'] = values['rms_common_k']
            if not all(math.isfinite(float(value)) for key, value in row.items()
                       if isinstance(value, (int, float))):
                raise ValueError(f'Nonfinite metric in {directory}')
            rows.append(row)

    metadata_keys = ('seed_index', 'arm', 'run_dir', 'checkpoint_sha256',
                     'elapsed_training_seconds_basis', 'night_segment_count',
                     'timing_uses_wall_clock_approximation')
    metric_keys = [key for key in rows[0] if key not in metadata_keys and
                   isinstance(rows[0][key], (int, float)) and not isinstance(rows[0][key], bool)]
    aggregates = {}
    for arm in arms:
        selected = [row for row in rows if row['arm'] == arm]
        for key in metric_keys:
            values = np.array([row[key] for row in selected], dtype=float)
            aggregates[f'{arm}.{key}'] = {
                'values': values.tolist(), 'mean': float(values.mean()),
                'sample_sd': float(values.std(ddof=1)),
                'min': float(values.min()), 'max': float(values.max())}
    contrasts = {}
    for key in metric_keys:
        difference = np.array([next(row for row in rows if row['seed_index'] == seed and row['arm'] == arms[1])[key] -
                               next(row for row in rows if row['seed_index'] == seed and row['arm'] == arms[0])[key]
                               for seed in (1, 2, 3)])
        mean, sd = float(difference.mean()), float(difference.std(ddof=1))
        half = T_CRIT_DF2 * sd / math.sqrt(3)
        contrasts[f'{arms[1]}_minus_{arms[0]}.{key}'] = {
            'paired_differences': difference.tolist(), 'mean': mean, 'sample_sd': sd,
            'exploratory_95_percent_paired_t_interval': [mean - half, mean + half]}
    output = {
        'family': family, 'run_count': len(rows),
        'initialization_protocol': 'independent fresh random weights, k=1, uniform source, independent sampling streams across pairs',
        'reference_protocol': 'common normalization and finest named S4 reference; all material metrics retained',
        'statistical_note': 'n=3 independent pairs; exploratory descriptive variability, not a high-precision uncertainty estimate',
        'timing_note': 'Night-run elapsed time sums all segments. If a hard-terminated segment lacks training elapsed time, its active wall time is used and explicitly labelled as an approximation.',
        'rows': rows, 'aggregates': aggregates, 'paired_contrasts': contrasts,
    }
    analysis = ROOT / 'results' / 'analysis'
    write(analysis / f'case10_{family}_independent_metrics.json', output)
    with (analysis / f'case10_{family}_independent_metrics.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, arms, ROOT / 'results' / 'figures' / f'case10_{family}_independent.png')
    print(json.dumps({'family': family, 'run_count': len(rows), 'aggregates': aggregates,
                      'paired_contrasts': contrasts}, indent=2), flush=True)


def plot(rows, arms, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), constrained_layout=True)
    metrics = [('global_relative_l2', 'Global flux relative L2 (%)'),
               ('rod_relative_l2', 'Rod flux relative L2 (%)'),
               ('rod_residual_rms_common_k', 'Rod transport residual RMS'),
               ('global_symmetric_balance_defect', 'Global symmetric balance defect (%)')]
    x = np.arange(3)
    width = .36
    for axis, (key, label) in zip(axes.flat, metrics):
        for offset, arm, color in ((-width / 2, arms[0], '#4878A8'), (width / 2, arms[1], '#D56A45')):
            values = np.array([next(row for row in rows if row['seed_index'] == seed and row['arm'] == arm)[key]
                               for seed in (1, 2, 3)])
            if key.endswith('relative_l2') or key == 'global_symmetric_balance_defect':
                values = values * 100
            axis.bar(x + offset, values, width, label=arm, color=color, alpha=.85)
            axis.scatter(x + offset, values, color='black', s=13, zorder=3)
        axis.set_xticks(x, ['Seed 1', 'Seed 2', 'Seed 3'])
        axis.set_ylabel(label)
        axis.grid(axis='y', alpha=.2)
        axis.legend(frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', choices=['small', 'large'], required=True)
    parser.add_argument('--run-audits', action='store_true')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    if args.run_audits:
        run_physics(args.family, args.gpu)
    summarize(args.family)


if __name__ == '__main__':
    main()
