#!/usr/bin/env python3
"""Smoke-test matrix plotting with isolated synthetic records, never formal output."""
from __future__ import annotations
import copy
import json
from pathlib import Path

import numpy as np
import plot_revision_figures as base
import plot_revision_matrices as plots

ROOT = plots.ROOT
base.OUT = ROOT / 'results' / 'smoke' / 'plot_validation'


def case7_record(arm, seed, run_root):
    template = json.loads((ROOT / 'results/analysis/smoke_source_metrics_latest.json').read_text())['records'][0]
    r = copy.deepcopy(template)
    r.update(arm=arm, seed=seed, run_root=run_root,
             k_error_pcm=100. + seed % 100, normalized_flux_relative_l2=.02,
             angular_residual_relative_l2=1.1, relative_balance_residual=.002)
    return r


def case7_data():
    controlled = list(plots.CASE7_ARMS)
    source = list(plots.SOURCE_LABELS)
    records = []
    for arm in controlled:
        for seed in (101, 202, 303):
            records.append(case7_record(arm, seed, 'case7_controlled20'))
    for arm in source:
        seeds = (101, 202, 303) if arm.startswith('without_') else (101, 202)
        for seed in seeds:
            r = case7_record(arm, seed, 'case7_source_structure')
            if arm.startswith('damping_'):
                r['outer_history'] = dict(outer_iter=list(range(1, 21)),
                                          k_new_error_pcm=(1000 / np.arange(1, 21)).tolist())
            records.append(r)
    for arm in ('soft_nbc25', 'soft_nbc400', 'soft_nbc1000', 'soft_nbc2000', 'soft_nbc4000',
                'soft_joint1000', 'soft_joint2000', 'soft_joint4000', 'soft_lr0.0003', 'soft_lr0.003'):
        for seed in (101, 202, 303):
            records.append(case7_record(arm, seed, 'case7_optimization20'))
    assert len(records) == 104
    return dict(records=records)


def inverse_record(group, seed, noise=0., sensors=64, layout='uniform', bias=0., regions=(0,)):
    template = json.loads((ROOT / 'results/analysis/smoke_inverse_metrics.json').read_text())['records'][0]
    r = copy.deepcopy(template)
    truth = [.8, .7][:len(regions)]
    region_tag = '-'.join(map(str, regions))
    config_id = (f'{group}_n{noise:.2f}_m{sensors}_{layout}'
                 f'_kb{bias:+.2f}_r{region_tag}')
    r.update(group=group, seed=seed, noise=noise, sensors=sensors, layout=layout,
             keff_bias=bias, regions=list(regions), truth=truth,
             inferred=[v * .96 for v in truth], absolute_relative_error=[.04] * len(regions),
             config_id=config_id, run_tag=f'{config_id}_rep{seed}')
    return r


def inverse_data():
    records = []
    for noise in (0., .01, .05, .10):
        for seed in (101, 202, 303):
            records.append(inverse_record('noise', seed, noise=noise))
    for sensors in (16, 256):
        for seed in (101, 202, 303):
            records.append(inverse_record('sensor_count', seed, noise=.05, sensors=sensors))
    for layout in ('random', 'outside_target'):
        for seed in (101, 202, 303):
            records.append(inverse_record('sensor_layout', seed, noise=.05, layout=layout))
    for bias in (-.05, .05):
        for seed in (101, 202, 303):
            records.append(inverse_record('biased_k', seed, bias=bias))
    for noise in (0., .05):
        for seed in (101, 202, 303):
            records.append(inverse_record('multi_parameter', seed, noise=noise, regions=(0, 2)))
    assert len(records) == 36
    return dict(records=records)


def confirmation_data():
    records = [r for r in inverse_data()['records'] if
               (r['group'] == 'noise' and r['noise'] in (0., .05)) or
               (r['group'] == 'sensor_count' and r['sensors'] == 256) or
               r['group'] == 'biased_k' or
               (r['group'] == 'multi_parameter' and r['noise'] == .05)]
    assert len(records) == 18
    return dict(records=records)


def discrepancy_data():
    records = []
    for bias in (-.05, .05):
        for noise in (0., .05):
            for seed in (101, 202, 303):
                r = inverse_record('model', seed, noise=noise)
                r['sigma_t_model_bias'] = bias
                records.append(r)
    return dict(records=records)


def boundary_data():
    runs = {}
    for arm in ('hard_ie_original', 'hard_char_original',
                'hard_ie_discrete_additive', 'hard_ie_discrete_multiplicative'):
        for seed in (101, 202, 303):
            tag = f'{arm}_seed{seed}'
            runs[tag] = dict(summary=dict(global_corrected_min=-1e-5,
                                          any_negative_corrected=True,
                                          max_discrete_boundary_abs=1e-3,
                                          max_grazing_boundary_abs=1e-2),
                             groups={'uniform': dict(corrected_negative_fraction=.01)})
    return dict(run_count=12, failures=[], runs=runs)


def main():
    c7 = case7_data()
    inv = inverse_data()
    dis = discrepancy_data()
    timing_records = [case7_record(a, 101, 'case7_timing_isolated')
                      for a in ('hard_ie_original', 'hard_char_original',
                                'hard_ie_discrete_additive', 'hard_ie_discrete_multiplicative',
                                'soft_original', 'soft_wide_matched', 'hard_ie_narrow_matched')]
    costs = json.loads((ROOT / 'results/analysis/case7_costs_isolated_coresident.json').read_text())
    reference = json.loads((ROOT / 'results/analysis/case7_reference_convergence.json').read_text())
    plots.case7_accuracy(c7)
    plots.case7_soft_optimization(c7)
    plots.case7_sampling_refinement(c7)
    plots.case7_source_iteration(c7)
    plots.case7_structure_and_residuals(c7)
    plots.case7_formal_boundary_audit(boundary_data())
    plots.case7_cost_accuracy(c7, dict(records=timing_records), costs, reference)
    plots.case6_measurements(inv)
    plots.case6_multi_and_discrepancy(inv, dis)
    plots.case6_convergence(inv)
    plots.case6_high_sampling_confirmation(confirmation_data())
    print('Synthetic plotting smoke test passed; output:', base.OUT)


if __name__ == '__main__':
    main()
