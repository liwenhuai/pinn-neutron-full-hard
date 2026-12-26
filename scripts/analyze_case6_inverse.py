#!/usr/bin/env python3
"""Aggregate CASE6 noise, sensor, biased-k and multi-parameter experiments."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]


def describe(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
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
    ap.add_argument('--run-root', type=Path, default=ROOT / 'results' / 'case6_inverse_matrix')
    ap.add_argument('--output', type=Path, default=ROOT / 'results' / 'analysis' / 'case6_inverse_metrics')
    args_cli = ap.parse_args()
    records = []
    for run_file in sorted(args_cli.run_root.glob('*/run.json')):
        directory = run_file.parent
        run = json.loads(run_file.read_text(encoding='utf-8'))
        a = run['args']
        tag = a.get('run_tag', directory.name)
        group = tag.split('_n', 1)[0]
        config_id = tag.rsplit('_rep', 1)[0]
        inferred = np.asarray(run['inferred'], dtype=float)
        truth = np.asarray(run['truth'], dtype=float)
        signed = inferred - truth
        record = dict(name=directory.name, path=str(directory), group=group, config_id=config_id, run_tag=tag,
                      seed=int(a['seed']), noise=float(a['noise_level']), sensors=int(a['n_measurements']),
                      epochs=int(a['epochs']), n_interior=int(a['n_interior']),
                      n_bc_per_face=int(a['n_bc_per_face']), n_leak_sample=int(a['n_leak_sample']),
                      layout=a['measurement_layout'], keff_bias=float(a['keff_bias']),
                      sigma_t_model_bias=float(a.get('sigma_t_model_bias', 0.)),
                      sigma_s_model_bias=float(a.get('sigma_s_model_bias', 0.)),
                      regions=run['infer_regions'], inferred=inferred.tolist(), truth=truth.tolist(),
                      signed_error=signed.tolist(), absolute_relative_error=np.abs(signed / truth).tolist(),
                      normalized_flux_relative_l2=float(run['normalized_flux_relative_l2']),
                      final_measurement_rmse=float(run['final_measurement_rmse']),
                      wall_seconds=float(run['wall_seconds']),
                      peak_gpu_allocated_mib=float(run['peak_gpu_allocated_mib']),
                      sensor_region_counts=run.get('sensor_region_counts', {}),
                      sensor_target_fraction=run.get('sensor_target_fraction'),
                      objective_landscape=run.get('objective_landscape'),
                      model_trainable_parameters=int(run['trainable_parameters']),
                      # Include each inferred physical cross section as a
                      # trainable scalar in addition to the neural networks.
                      trainable_parameters=int(run['trainable_parameters']) + len(run['infer_regions']))
        landscape = run.get('objective_landscape') or {}
        record.update(
            hessian_positive_definite=landscape.get('hessian_positive_definite'),
            hessian_condition_number=landscape.get('hessian_condition_number'),
            normalized_off_diagonal_curvature=landscape.get('normalized_off_diagonal_curvature'),
            objective_minimum_is_central=landscape.get('minimum_is_central'),
            objective_fractional_step=landscape.get('fractional_step'))
        history_file = directory / 'inverse_history.npz'
        if history_file.exists():
            with np.load(history_file) as hist:
                epochs = hist['epoch']
                values = hist['nu_sigma_f_values']
                record['last_logged_epoch'] = int(epochs[-1])
                record['last_three_parameter_values'] = values[-3:].tolist()
                record['last_interval_absolute_change'] = np.abs(values[-1] - values[-2]).tolist()
                record['last_interval_relative_change'] = np.abs((values[-1] - values[-2]) / truth).tolist()
                record['final_logged_pde_loss'] = float(hist['loss_pde'][-1])
                record['final_logged_measurement_mse'] = float(hist['loss_meas'][-1])
        records.append(record)
        print(directory.name, 'relative error', record['absolute_relative_error'],
              'last relative change', record.get('last_interval_relative_change'), flush=True)

    summaries = {}
    for config_id in sorted({r['config_id'] for r in records}):
        runs = [r for r in records if r['config_id'] == config_id]
        n_params = len(runs[0]['regions'])
        parameter_stats = []
        for j, region in enumerate(runs[0]['regions']):
            parameter_stats.append(dict(
                region=region, truth=runs[0]['truth'][j],
                inferred=describe([r['inferred'][j] for r in runs]),
                signed_error=describe([r['signed_error'][j] for r in runs]),
                absolute_relative_error=describe([r['absolute_relative_error'][j] for r in runs]),
                last_interval_relative_change=describe([r.get('last_interval_relative_change', [np.nan] * n_params)[j] for r in runs]),
                success_below_5pct_count=sum(r['absolute_relative_error'][j] < .05 for r in runs)))
        summary = dict(runs=len(runs), seeds=sorted(r['seed'] for r in runs), group=runs[0]['group'],
                       noise=runs[0]['noise'], sensors=runs[0]['sensors'], layout=runs[0]['layout'],
                       keff_bias=runs[0]['keff_bias'], sigma_t_model_bias=runs[0]['sigma_t_model_bias'],
                       sigma_s_model_bias=runs[0]['sigma_s_model_bias'], regions=runs[0]['regions'],
                       parameters=parameter_stats,
                       normalized_flux_relative_l2=describe([r['normalized_flux_relative_l2'] for r in runs]),
                       sensor_target_fraction=describe([r.get('sensor_target_fraction') for r in runs]),
                       sensor_region_counts=[r.get('sensor_region_counts', {}) for r in runs],
                       wall_seconds=describe([r['wall_seconds'] for r in runs]),
                       peak_gpu_allocated_mib=describe([r['peak_gpu_allocated_mib'] for r in runs]),
                       fixed_network_objective=dict(
                           positive_definite_count=sum(r.get('hessian_positive_definite') is True for r in runs),
                           central_minimum_count=sum(r.get('objective_minimum_is_central') is True for r in runs),
                           hessian_condition_number=describe([r.get('hessian_condition_number') for r in runs]),
                           normalized_off_diagonal_curvature=describe(
                               [r.get('normalized_off_diagonal_curvature') for r in runs])))
        if n_params == 2 and len(runs) >= 3:
            estimates = np.asarray([r['inferred'] for r in runs])
            summary['descriptive_parameter_correlation'] = float(np.corrcoef(estimates.T)[0, 1])
            summary['correlation_note'] = 'Three repeated fits are insufficient for a stable correlation or posterior-uncertainty estimate.'
        summaries[config_id] = summary

    result = dict(records=records, summaries=summaries,
                  interval_note='Student-t intervals across three independent seeds are descriptive and very wide; they are not posterior detector-calibration intervals.',
                  objective_note=('Fixed-network objective curvature uses common random numbers and the actual fractional grid spacing. '
                                  'It is a local optimization diagnostic, not a posterior covariance, sensor-adjoint Jacobian, or global identifiability proof.'),
                  convergence_note='Last-interval parameter changes and final PDE/measurement losses are reported to prevent interpreting an unfinished fit as physical non-identifiability.')
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    args_cli.output.with_suffix('.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    fields = ['name', 'group', 'config_id', 'seed', 'noise', 'sensors', 'layout', 'keff_bias',
              'epochs', 'n_interior', 'n_bc_per_face', 'n_leak_sample',
              'sigma_t_model_bias', 'sigma_s_model_bias', 'regions', 'inferred', 'truth',
              'signed_error', 'absolute_relative_error', 'last_interval_relative_change',
              'normalized_flux_relative_l2', 'final_measurement_rmse', 'final_logged_pde_loss',
              'sensor_target_fraction', 'sensor_region_counts', 'hessian_positive_definite',
              'hessian_condition_number', 'normalized_off_diagonal_curvature',
              'objective_minimum_is_central', 'objective_fractional_step',
              'wall_seconds', 'peak_gpu_allocated_mib', 'trainable_parameters', 'path']
    with args_cli.output.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in fields})
    print('Analyzed', len(records), 'runs. Wrote', args_cli.output.with_suffix('.json'), flush=True)


if __name__ == '__main__':
    main()
