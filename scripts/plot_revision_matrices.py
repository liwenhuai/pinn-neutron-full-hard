#!/usr/bin/env python3
"""Publication figures for completed CASE6/CASE7 controlled matrices.

Every function consumes the aggregated machine-readable records, not log text.
The script refuses incomplete formal matrices so that screening or smoke runs
cannot silently become revision evidence.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_revision_figures import COLORS, ROOT, ANALYSIS, OUT, label_panel, save

CASE7_ARMS = {
    'hard_ie_original': 'Hard IE, original',
    'hard_char_original': 'Hard CHAR, original',
    'hard_ie_discrete_additive': 'Hard IE, discrete additive',
    'hard_ie_discrete_multiplicative': 'Hard IE, discrete multiplicative',
    'soft_original': 'Soft, original',
    'soft_wide_matched': 'Soft, widened',
    'hard_ie_narrow_matched': 'Hard IE, reduced',
    'soft_w20': 'Soft, penalty 20',
    'soft_w2000': 'Soft, penalty 2000',
    'soft_norm': 'Soft, normalization',
    'soft_adaptive': 'Soft, adaptive balance',
}
SOURCE_LABELS = {
    'damping_0.1': 'Damping 0.1', 'damping_0.3': 'Damping 0.3',
    'damping_0.6': 'Damping 0.6', 'damping_1.0': 'Damping 1.0',
    'underconverged_inner_20': '20 inner epochs',
    'underconverged_inner_50': '50 inner epochs',
    'initial_flux_linear': 'Linear flux', 'initial_flux_checkerboard': 'Checkerboard flux',
    'initial_flux_random': 'Random flux', 'initial_flux_zeros': 'Zero flux',
    'initial_k_0.5': 'Initial k = 0.5', 'initial_k_1.5': 'Initial k = 1.5',
    'leakage_samples_500': '500 surface samples',
    'leakage_samples_2000': '2000 surface samples',
    'single_fixed_source': 'One fixed-source solve',
    'previous_network_source': 'Previous-network source',
    'without_nodal_interpolation': 'Without nodal interpolation',
    'without_reflective_mapping': 'Without reflective mapping',
    'without_vacuum_correction': 'Without vacuum correction',
}


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f'Required formal analysis is missing: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def require_count(records, expected, label):
    if len(records) != expected:
        raise RuntimeError(f'{label}: expected {expected} complete records, found {len(records)}')


def grouped(records, arms):
    return [[r for r in records if r['arm'] == arm] for arm in arms]


def values(rows, key, scale=1.0, absolute=False):
    ans = np.asarray([r[key] for r in rows], dtype=float) * scale
    # CASE6 stores one error per inferred region. For configuration-level
    # summaries use its arithmetic mean; the two parameters are also plotted
    # separately in the dedicated multiparameter figure.
    if ans.ndim > 1:
        ans = np.mean(ans, axis=tuple(range(1, ans.ndim)))
    return np.abs(ans) if absolute else ans


def raw_and_mean(ax, rows_by_arm, key, labels, scale=1.0, absolute=False,
                 colors=None, log=False, ylabel='', title=None, rotate=35):
    x = np.arange(len(rows_by_arm))
    for i, rows in enumerate(rows_by_arm):
        if not rows:
            raise RuntimeError(f'Missing arm {labels[i]}')
        vals = values(rows, key, scale, absolute)
        color = colors[i] if colors is not None else COLORS['blue']
        jitter = np.linspace(-.09, .09, len(vals)) if len(vals) > 1 else np.zeros(1)
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=24, color=color,
                   alpha=.72, edgecolor='white', linewidth=.35, zorder=3)
        mean = float(vals.mean())
        ax.plot([i - .20, i + .20], [mean, mean], color='black', lw=1.5, zorder=4)
        ax.annotate(f'{mean:.3g}', (i, mean), xytext=(0, 6), textcoords='offset points',
                    ha='center', fontsize=7.5)
    ax.set_xticks(x, labels, rotation=rotate, ha='right' if rotate else 'center')
    ax.set_ylabel(ylabel)
    ax.set_xlim(-.55, len(labels) - .45)
    ax.grid(axis='y', alpha=.22, which='both')
    if log:
        ax.set_yscale('log')
    if title:
        ax.set_title(title)


def case7_accuracy(data):
    records = data['records']
    arms = ['hard_ie_original', 'hard_char_original', 'hard_ie_discrete_additive',
            'hard_ie_discrete_multiplicative', 'soft_original', 'soft_wide_matched',
            'hard_ie_narrow_matched']
    labels = [CASE7_ARMS[a] for a in arms]
    colors = [COLORS['blue'], COLORS['green'], COLORS['purple'], COLORS['lightblue'],
              COLORS['orange'], COLORS['red'], COLORS['gray']]
    rows = grouped(records, arms)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.7))
    raw_and_mean(axes[0], rows, 'k_error_pcm', labels, absolute=True, colors=colors,
                 log=True, ylabel=r'Absolute $k_{\mathrm{eff}}$ error (pcm)',
                 title='Independent seeds; bars show arithmetic means')
    label_panel(axes[0], '(a)')
    raw_and_mean(axes[1], rows, 'normalized_flux_relative_l2', labels, scale=100,
                 colors=colors, log=True, ylabel='Normalized scalar-flux relative L2 error (%)',
                 title='Common grid; OpenMC 100$^3$ reference')
    label_panel(axes[1], '(b)')
    save(fig, 'case7_controlled_multiseed_accuracy')


def case7_soft_optimization(data):
    records = data['records']
    arms = ['soft_original', 'soft_w20', 'soft_w2000', 'soft_norm', 'soft_adaptive',
            'soft_lr0.0003', 'soft_lr0.003']
    labels = ['Original', 'Penalty 20', 'Penalty 2000', 'Normalization', 'Adaptive balance',
              r'Learning rate $3\times10^{-4}$', r'Learning rate $3\times10^{-3}$']
    rows = grouped(records, arms)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
    raw_and_mean(axes[0], rows, 'k_error_pcm', labels, absolute=True, log=True,
                 ylabel=r'Absolute $k_{\mathrm{eff}}$ error (pcm)')
    label_panel(axes[0], '(a)')
    raw_and_mean(axes[1], rows, 'normalized_flux_relative_l2', labels, scale=100, log=True,
                 ylabel='Normalized scalar-flux relative L2 error (%)')
    label_panel(axes[1], '(b)')
    save(fig, 'case7_soft_optimization_sensitivity')


def case7_sampling_refinement(data):
    records = data['records']
    boundary = ['soft_nbc400', 'soft_nbc1000', 'soft_nbc2000', 'soft_nbc4000']
    joint = ['soft_nbc400', 'soft_joint1000', 'soft_joint2000', 'soft_joint4000']
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.2))
    for column, (key, scale, absolute, ylabel) in enumerate((
            ('k_error_pcm', 1., True, r'Absolute $k_{\mathrm{eff}}$ error (pcm)'),
            ('normalized_flux_relative_l2', 100., False, 'Normalized scalar-flux relative L2 error (%)'))):
        raw_and_mean(axes[0, column], grouped(records, boundary), key,
                     ['400', '1000', '2000', '4000'], scale=scale, absolute=absolute, log=True,
                     ylabel=ylabel, title='Boundary-only refinement; 1000 interior points', rotate=0)
        raw_and_mean(axes[1, column], grouped(records, joint), key,
                     ['400 / 1000', '1000 / 4000', '2000 / 8000', '4000 / 16000'],
                     scale=scale, absolute=absolute, log=True,
                     ylabel=ylabel, title='Joint refinement; boundary / interior points', rotate=0)
    for ax, letter in zip(axes.flat, 'abcd'):
        label_panel(ax, f'({letter})')
    fig.supxlabel('Samples per boundary face (and interior points for joint refinement)')
    save(fig, 'case7_high_sampling_refinement')


def case6_high_sampling_confirmation(data):
    records = data['records']
    configs = [
        'noise_n0.00_m64_uniform_kb+0.00_r0',
        'noise_n0.05_m64_uniform_kb+0.00_r0',
        'sensor_count_n0.05_m256_uniform_kb+0.00_r0',
        'biased_k_n0.00_m64_uniform_kb-0.05_r0',
        'biased_k_n0.00_m64_uniform_kb+0.05_r0',
        'multi_parameter_n0.05_m64_uniform_kb+0.00_r0-2',
    ]
    labels = ['Baseline', '5% noise', '256 sensors', 'k bias −5%', 'k bias +5%', 'Two parameters']
    rows = [[r for r in records if r['config_id'] == config] for config in configs]
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8))
    raw_and_mean(axes[0], rows, 'absolute_relative_error', labels, scale=100, log=True,
                 ylabel='Absolute parameter relative error (%)', rotate=25,
                 title='Fresh 3000-epoch high-sampling confirmation')
    raw_and_mean(axes[1], rows, 'normalized_flux_relative_l2', labels, scale=100, log=True,
                 ylabel='Normalized scalar-flux relative L2 error (%)', rotate=25,
                 title='2000 interior; 500 boundary and leakage samples per face')
    for ax, letter in zip(axes, 'ab'):
        label_panel(ax, f'({letter})')
    save(fig, 'case6_high_sampling_confirmation')


def case7_source_iteration(data):
    records = data['records']
    damping = [f'damping_{v:.1f}' for v in (.1, .3, .6, 1.)]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5))
    ax = axes[0]
    for arm, color in zip(damping, (COLORS['red'], COLORS['orange'], COLORS['green'], COLORS['blue'])):
        for r in [r for r in records if r['arm'] == arm]:
            h = r['outer_history']
            ax.plot(h['outer_iter'], np.abs(h['k_new_error_pcm']), lw=1.0, alpha=.45, color=color)
        group = [r for r in records if r['arm'] == arm]
        length = min(len(r['outer_history']['outer_iter']) for r in group)
        mean = np.mean([np.abs(r['outer_history']['k_new_error_pcm'][:length]) for r in group], axis=0)
        ax.plot(group[0]['outer_history']['outer_iter'][:length], mean, lw=2.0,
                color=color, label=SOURCE_LABELS[arm])
    ax.axvline(20, color='black', ls=':', lw=.8)
    ax.set_yscale('log')
    ax.set_xlabel('Outer source iteration')
    ax.set_ylabel(r'Absolute undamped $k_{\mathrm{new}}$ error (pcm)')
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.2, which='both')
    label_panel(ax, '(a)')

    init = ['initial_flux_linear', 'initial_flux_checkerboard', 'initial_flux_random',
            'initial_flux_zeros', 'initial_k_0.5', 'initial_k_1.5']
    rows = grouped(records, init)
    raw_and_mean(axes[1], rows, 'k_error_pcm', [SOURCE_LABELS[a] for a in init],
                 absolute=True, log=True, ylabel=r'Absolute final $k_{\mathrm{eff}}$ error (pcm)',
                 rotate=28)
    label_panel(axes[1], '(b)')

    other = ['underconverged_inner_20', 'underconverged_inner_50',
             'leakage_samples_500', 'leakage_samples_2000',
             'single_fixed_source', 'previous_network_source']
    rows = grouped(records, other)
    raw_and_mean(axes[2], rows, 'k_error_pcm', [SOURCE_LABELS[a] for a in other],
                 absolute=True, log=True, ylabel=r'Absolute final $k_{\mathrm{eff}}$ error (pcm)',
                 rotate=28)
    label_panel(axes[2], '(c)')
    save(fig, 'case7_source_iteration_sensitivity')


def case7_structure_and_residuals(data):
    records = data['records']
    arms = ['hard_ie_original', 'without_nodal_interpolation', 'without_reflective_mapping',
            'without_vacuum_correction']
    labels = ['Complete Hard IE', 'No nodal interpolation', 'No reflective mapping',
              'No vacuum correction']
    rows = grouped(records, arms)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    raw_and_mean(axes[0], rows, 'k_error_pcm', labels, absolute=True, log=True,
                 ylabel=r'Absolute $k_{\mathrm{eff}}$ error (pcm)', rotate=25)
    label_panel(axes[0], '(a)')
    raw_and_mean(axes[1], rows, 'angular_residual_relative_l2', labels, log=True,
                 ylabel='Finite-difference angular residual / source L2', rotate=25)
    label_panel(axes[1], '(b)')
    raw_and_mean(axes[2], rows, 'relative_balance_residual', labels, absolute=True, log=True,
                 ylabel='Absolute independent neutron-balance residual', rotate=25)
    label_panel(axes[2], '(c)')
    save(fig, 'case7_structural_ablation_and_residuals')


def case7_cost_accuracy(controlled, timing, costs, reference):
    timing_records = timing['records']
    require_count(timing_records, 7, 'Isolated CASE7 timing')
    arms = ['hard_ie_original', 'hard_char_original', 'hard_ie_discrete_additive',
            'hard_ie_discrete_multiplicative', 'soft_original', 'soft_wide_matched',
            'hard_ie_narrow_matched']
    rows = grouped(timing_records, arms)
    labels = [CASE7_ARMS[a] for a in arms]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.6))
    x = np.arange(len(arms))
    times = np.asarray([r[0]['wall_seconds'] / 3600 for r in rows])
    flux = np.asarray([r[0]['normalized_flux_relative_l2'] * 100 for r in rows])
    colors = [COLORS['orange'] if a.startswith('soft') else COLORS['blue'] for a in arms]
    axes[0].scatter(times, flux, s=65, c=colors)
    label_offsets = {
        'Hard IE, original': (6, 12),
        'Hard IE, discrete additive': (6, -18),
        'Hard IE, reduced': (-6, 8),
        'Soft, widened': (6, -14),
    }
    for xi, yi, label in zip(times, flux, labels):
        axes[0].annotate(label, (xi, yi), xytext=label_offsets.get(label, (4, 5)),
                         textcoords='offset points', fontsize=7.5,
                         ha='right' if label == 'Hard IE, reduced' else 'left')
    axes[0].set_xlabel('Isolated training wall time (hours)')
    axes[0].set_ylabel('Normalized scalar-flux relative L2 error (%)')
    axes[0].set_yscale('log')
    axes[0].grid(alpha=.2, which='both')
    axes[0].set_title('One GPU, identical epoch budget; not an equal-accuracy claim')
    label_panel(axes[0], '(a)')
    inference_ms = [costs['arms'][a]['inference_mean_ms_over_5'] for a in arms]
    axes[1].bar(x, inference_ms, color=colors)
    axes[1].set_xticks(x, labels, rotation=35, ha='right')
    axes[1].set_ylabel('Inference time per 768 angular inputs (ms)')
    axes[1].set_yscale('log')
    axes[1].grid(axis='y', alpha=.2, which='both')
    ref_s = reference['selected_reference']['wall_seconds']
    axes[1].set_title(f'Deterministic reference solve: {ref_s:.1f} s (different algorithm and grid)')
    label_panel(axes[1], '(b)')
    save(fig, 'case7_isolated_cost_accuracy')


def case7_formal_boundary_audit(data):
    if data['run_count'] != 12 or data['failures']:
        raise RuntimeError(f"Incomplete formal boundary audit: count={data['run_count']}, failures={data['failures']}")
    records = []
    for tag, item in data['runs'].items():
        summary = item['summary']
        records.append(dict(
            arm=tag.rsplit('_seed', 1)[0], tag=tag,
            global_min=summary['global_corrected_min'],
            max_discrete=summary['max_discrete_boundary_abs'],
            max_grazing=summary['max_grazing_boundary_abs'],
            negative_fraction=max(group['corrected_negative_fraction']
                                  for group in item['groups'].values())))
    arms = ['hard_ie_original', 'hard_char_original',
            'hard_ie_discrete_additive', 'hard_ie_discrete_multiplicative']
    labels = ['Original IE\n(sigmoid, additive)', 'Original CHAR\n(sigmoid, additive)',
              'Discrete IE\n(additive)', 'Discrete IE\n(multiplicative)']
    rows = grouped(records, arms)
    colors = [COLORS['blue'], COLORS['green'], COLORS['orange'], COLORS['purple']]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    raw_and_mean(axes[0, 0], rows, 'global_min', labels, colors=colors,
                 ylabel='Minimum sampled corrected angular flux', rotate=0,
                 title='No clipping or post-processing')
    raw_and_mean(axes[0, 1], rows, 'negative_fraction', labels, scale=100, colors=colors,
                 ylabel='Maximum group negative-value fraction (%)', rotate=0,
                 title='Worst sampled spatial group per checkpoint')
    raw_and_mean(axes[1, 0], rows, 'max_discrete', labels, colors=colors,
                 ylabel=r'Maximum $|\psi|$ for incoming discrete directions', rotate=0,
                 title='All three vacuum faces and all incoming directions')
    raw_and_mean(axes[1, 1], rows, 'max_grazing', labels, colors=colors,
                 ylabel=r'Maximum $|\psi|$ for additional incoming directions', rotate=0,
                 title=r'Near-grazing tests: $|\Omega_n|=10^{-8}$ to $0.2666$')
    for ax, letter in zip(axes.flat, 'abcd'):
        label_panel(ax, f'({letter})')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3), useMathText=True)
    save(fig, 'case7_formal_boundary_and_nonnegativity')


def case6_measurements(data):
    records = data['records']
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.0))
    noise_levels = [0., .01, .05, .10]
    for ax, levels, title in ((axes[0, 0], noise_levels, 'Multiplicative Gaussian measurement noise'),):
        rows = [[r for r in records if r['group'] == 'noise' and
                 math.isclose(r['noise'], n) and r['sensors'] == 64 and
                 r['layout'] == 'uniform' and r['regions'] == [0] and r['keff_bias'] == 0]
                for n in levels]
        raw_and_mean(ax, rows, 'absolute_relative_error', [f'{100*n:.0f}%' for n in levels],
                     scale=100, log=True, ylabel='Absolute parameter relative error (%)',
                     title=title, rotate=0)
        ax.set_xlabel('Noise standard deviation')
    label_panel(axes[0, 0], '(a)')

    counts = [16, 64, 256]
    rows = [[r for r in records if r['group'] in ('noise', 'sensor_count') and
             r['sensors'] == n and math.isclose(r['noise'], .05) and
             r['layout'] == 'uniform' and r['regions'] == [0] and r['keff_bias'] == 0]
            for n in counts]
    raw_and_mean(axes[0, 1], rows, 'absolute_relative_error', [str(n) for n in counts],
                 scale=100, log=True, ylabel='Absolute parameter relative error (%)',
                 title='Sensor-count sensitivity at 5% noise', rotate=0)
    axes[0, 1].set_xlabel('Number of synthetic flux measurements')
    label_panel(axes[0, 1], '(b)')

    layouts = ['uniform', 'random', 'outside_target']
    rows = [[r for r in records if r['layout'] == layout and r['sensors'] == 64 and
             math.isclose(r['noise'], .05) and r['regions'] == [0] and r['keff_bias'] == 0 and
             r['group'] in ('noise', 'sensor_layout')]
            for layout in layouts]
    raw_and_mean(axes[1, 0], rows, 'absolute_relative_error',
                 ['Uniform', 'Random', 'Outside target region'], scale=100, log=True,
                 ylabel='Absolute parameter relative error (%)',
                 title='Spatial sensor placement at 5% noise', rotate=0)
    label_panel(axes[1, 0], '(c)')

    biases = [-.05, 0., .05]
    rows = [[r for r in records if r['keff_bias'] == bias and r['sensors'] == 64 and
             r['layout'] == 'uniform' and r['noise'] == 0 and r['regions'] == [0] and
             r['group'] in ('noise', 'biased_k')]
            for bias in biases]
    raw_and_mean(axes[1, 1], rows, 'absolute_relative_error',
                 ['−5%', 'Unbiased', '+5%'], scale=100, log=True,
                 ylabel='Absolute parameter relative error (%)',
                 title='Biased eigenvalue constraint; noiseless flux', rotate=0)
    axes[1, 1].set_xlabel('Bias imposed on the prescribed eigenvalue')
    label_panel(axes[1, 1], '(d)')
    save(fig, 'case6_inverse_measurement_robustness')


def case6_multi_and_discrepancy(inverse, discrepancy):
    records = inverse['records']
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    ax = axes[0]
    for noise, color in ((0., COLORS['blue']), (.05, COLORS['orange'])):
        rows = [r for r in records if r['group'] == 'multi_parameter' and math.isclose(r['noise'], noise)]
        x = np.asarray([r['inferred'][0] for r in rows])
        y = np.asarray([r['inferred'][1] for r in rows])
        ax.scatter(x, y, s=55, color=color, label=f'Noise {100*noise:.0f}%')
        ax.scatter([x.mean()], [y.mean()], marker='X', s=120, color=color, edgecolor='black')
    ax.scatter([.8], [.7], marker='*', s=190, color=COLORS['red'], label='Truth', zorder=5)
    ax.set_xlabel(r'Recovered $\nu\Sigma_{f,0}$')
    ax.set_ylabel(r'Recovered $\nu\Sigma_{f,2}$')
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    ax.set_title('Simultaneous two-parameter recovery; crosses are seed means')
    label_panel(ax, '(a)')

    biases = [-.05, .05]
    noises = [0., .05]
    rows = []
    labels = []
    for bias in biases:
        for noise in noises:
            rows.append([r for r in discrepancy['records'] if
                         math.isclose(r['sigma_t_model_bias'], bias) and math.isclose(r['noise'], noise)])
            labels.append(f'Model {100*bias:+.0f}%\nNoise {100*noise:.0f}%')
    raw_and_mean(axes[1], rows, 'absolute_relative_error', labels, scale=100, log=True,
                 ylabel='Absolute parameter relative error (%)',
                 title='Total-cross-section discrepancy in the inverse model', rotate=0)
    label_panel(axes[1], '(b)')
    save(fig, 'case6_multiparameter_and_model_discrepancy')


def case6_convergence(data):
    rows = [r for r in data['records'] if r['group'] == 'noise' and r['noise'] == 0 and
            r['sensors'] == 64 and r['layout'] == 'uniform' and r['regions'] == [0]]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
    for r in rows:
        path = Path(r['path'])
        if not path.is_absolute():
            path = ROOT / path
        with np.load(path / 'inverse_history.npz') as h:
            epochs = h['epoch']
            parameter = h['nu_sigma_f_values'][:, 0]
            pde = h['loss_pde']
        axes[0].plot(epochs, parameter, lw=1.2, label=f"Seed {r['seed']}")
        axes[1].semilogy(epochs, pde, lw=1.2, label=f"Seed {r['seed']}")
    axes[0].axhline(.8, color='black', ls='--', lw=1.0, label='Truth')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel(r'Recovered $\nu\Sigma_{f,0}$')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Transport-equation training loss')
    for ax, letter in zip(axes, 'ab'):
        ax.grid(alpha=.2, which='both')
        ax.legend(frameon=False)
        label_panel(ax, f'({letter})')
    save(fig, 'case6_inverse_convergence_3000_epochs')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case7', type=Path,
                    default=ANALYSIS / 'case7_controlled_metrics.json')
    ap.add_argument('--timing', type=Path,
                    default=ANALYSIS / 'case7_timing_metrics.json')
    ap.add_argument('--costs', type=Path,
                    default=ANALYSIS / 'case7_costs_isolated.json')
    ap.add_argument('--screening', type=Path,
                    default=ANALYSIS / 'case6_inverse_screening1000.json')
    ap.add_argument('--inverse', type=Path,
                    default=ANALYSIS / 'case6_inverse_metrics_3000.json')
    ap.add_argument('--discrepancy', type=Path,
                    default=ANALYSIS / 'case6_model_discrepancy_metrics.json')
    ap.add_argument('--boundary', type=Path,
                    default=ROOT / 'results' / 'formal_boundary_audit' / 'summary.json')
    args = ap.parse_args()
    case7 = load_json(args.case7)
    require_count(case7['records'], 104, 'Combined formal CASE7 matrix')
    case7_accuracy(case7)
    case7_soft_optimization(case7)
    case7_sampling_refinement(case7)
    case7_source_iteration(case7)
    case7_structure_and_residuals(case7)
    case7_formal_boundary_audit(load_json(args.boundary))
    timing = load_json(args.timing)
    costs = load_json(args.costs)
    reference = load_json(ANALYSIS / 'case7_reference_convergence.json')
    case7_cost_accuracy(case7, timing, costs, reference)
    screening = load_json(args.screening)
    inverse = load_json(args.inverse)
    discrepancy = load_json(args.discrepancy)
    require_count(screening['records'], 36, '1000-epoch CASE6 screening matrix')
    require_count(inverse['records'], 18, 'High-sampling CASE6 confirmation matrix')
    require_count(discrepancy['records'], 12, 'CASE6 model-discrepancy matrix')
    case6_measurements(screening)
    case6_multi_and_discrepancy(screening, discrepancy)
    case6_convergence(inverse)
    case6_high_sampling_confirmation(inverse)
    print('All formal matrix figures were generated from complete result sets.', flush=True)


if __name__ == '__main__':
    main()
