#!/usr/bin/env python3
"""Publication figures from completed, machine-readable revision results."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
OUT = ROOT / 'results' / 'figures'
ANALYSIS = ROOT / 'results' / 'analysis'
CASE10 = PROJECT / 'CASE10' / 'results' / 'six_vacuum' / 'major_revision_20261004'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.labelsize': 10,
    'axes.titlesize': 10.5, 'legend.fontsize': 8.5, 'xtick.labelsize': 9,
    'ytick.labelsize': 9, 'axes.linewidth': .8, 'figure.constrained_layout.use': True,
})
COLORS = dict(blue='#3264A8', orange='#E6842A', green='#2E8B70', red='#C44E52',
              purple='#8172B3', gray='#6B7280', lightblue='#72A6D4')


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print('Wrote', OUT / f'{name}.png', flush=True)


def label_panel(ax, label):
    ax.text(-.10, 1.12, label, transform=ax.transAxes, fontweight='bold', va='bottom')


def reference_convergence():
    data = json.loads((ANALYSIS / 'case7_reference_convergence.json').read_text(encoding='utf-8'))
    records = data['records']
    mc = json.loads((ANALYSIS / 'case7_openmc_comparison.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.8))

    ax = axes[0]
    for family, label, color, marker in (
            ('product', 'Product', COLORS['blue'], 'o'),
            ('level_symmetric', 'Level-symmetric', COLORS['orange'], 's')):
        rows = sorted((r for r in records if r['family'] == family and r['mesh'] == 80),
                      key=lambda r: r['order'])
        ax.plot([r['order'] for r in rows], [r['k_eff'] for r in rows], marker=marker,
                color=color, lw=1.6, ms=5, label=label)
    ax.axhline(mc['openmc_k_eff'], color=COLORS['green'], ls='--', lw=1.3, label='OpenMC mean')
    ax.set_xlabel(r'Angular order $N$ ($S_N$)')
    ax.set_ylabel(r'$k_{\mathrm{eff}}$ (80$^3$ mesh)')
    ax.set_xticks([4, 6, 8, 16, 24, 32])
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.set_ylim(.4788, .4840)
    ax.legend(frameon=False, loc='lower right')
    ax.grid(alpha=.2)
    label_panel(ax, '(a)')

    ax = axes[1]
    steps = data['angular_steps_mesh80']
    x = np.arange(len(steps))
    y = [s['relative_change_pcm'] for s in steps]
    ax.plot(x, y, color=COLORS['blue'], marker='o', lw=1.6)
    for xi, yi in zip(x, y):
        ax.annotate(f'{yi:.2f}', (xi, yi), xytext=(0, 7), textcoords='offset points', ha='center')
    ax.set_xticks(x, [f"{s['lower_order']}" + r'$\rightarrow$' + f"{s['higher_order']}" for s in steps])
    ax.set_yscale('log')
    ax.set_ylim(7., 400.)
    ax.set_xlabel(r'Product-quadrature refinement $S_N$')
    ax.set_ylabel(r'$|\Delta k_{\mathrm{eff}}|/k_{\mathrm{eff}}$ (pcm)')
    ax.grid(alpha=.2, which='both')
    label_panel(ax, '(b)')

    ax = axes[2]
    rows = sorted((r for r in records if r['family'] == 'product' and r['order'] == 32),
                  key=lambda r: r['mesh'])
    ax.plot([r['mesh'] for r in rows], [r['k_eff'] for r in rows], marker='o',
            color=COLORS['purple'], lw=1.6)
    ax.set_xticks([20, 40, 60, 80])
    ax.set_xlabel(r'Cells per spatial direction ($S_{32}$)')
    ax.set_ylabel(r'$k_{\mathrm{eff}}$')
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.grid(alpha=.2)
    last = data['mesh_steps'][-1]['relative_change_pcm']
    ax.annotate(f'60' + r'$\rightarrow$' + f'80: {last:.3f} pcm', xy=(80, rows[-1]['k_eff']),
                xytext=(-110, -30), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color=COLORS['gray']), color=COLORS['gray'])
    label_panel(ax, '(c)')
    save(fig, 'case7_reference_convergence')


def openmc_comparison():
    det_path = ROOT / 'results' / 'reference_conservative' / 'product_s32' / 'product_s32_mesh80.npz'
    mc_path = ROOT / 'reference_update_20261225' / 'openmc_case7_calc4_100cube.npz'
    comparison = json.loads((ANALYSIS / 'case7_openmc_comparison.json').read_text(encoding='utf-8'))
    with np.load(det_path) as det, np.load(mc_path) as mc:
        x, y, z = (mc[key] for key in ('x', 'y', 'z'))
        mc_phi = mc['scalar_flux'] if 'scalar_flux' in mc else mc['phi']
        if mc_phi.ndim == 1:
            mc_phi = mc_phi.reshape(len(z), len(y), len(x))
        mc_phi = mc_phi.transpose(2, 1, 0)
        rx, ry, rz = (det[key] for key in ('x', 'y', 'z'))
        RX, RY, RZ = np.meshgrid(rx, ry, rz, indexing='ij')
        interp = RegularGridInterpolator((x, y, z), mc_phi, bounds_error=True)
        mc_common = interp(np.column_stack((RX.ravel(), RY.ravel(), RZ.ravel()))).reshape(RX.shape)
        det_phi = np.asarray(det['phi'], dtype=float)
    det_phi /= det_phi.mean()
    mc_common /= mc_common.mean()
    mid = len(rz) // 2
    det_slice = det_phi[:, :, mid].T
    mc_slice = mc_common[:, :, mid].T
    difference = 100 * (det_slice - mc_slice) / mc_slice
    vmax = float(np.percentile(np.abs(difference), 99.5))
    extent = [0, 1, 0, 1]
    fig, axes = plt.subplots(1, 4, figsize=(14.2, 3.5))
    for ax, field, title in ((axes[0], det_slice, r'Deterministic $S_{32}$, 80$^3$'),
                             (axes[1], mc_slice, 'OpenMC interpolated')):
        im = ax.imshow(field, origin='lower', extent=extent, cmap='viridis')
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=.8, label=r'Normalized $\phi$')
    im = axes[2].imshow(difference, origin='lower', extent=extent, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    axes[2].set_title('Deterministic minus OpenMC')
    fig.colorbar(im, ax=axes[2], shrink=.8, label='Relative difference (%)')
    for ax in axes[:3]:
        ax.set_xlabel('x')
        ax.set_ylabel('y')
    regions = [int(k) for k in comparison['region_flux_relative_l2']]
    errors = [100 * comparison['region_flux_relative_l2'][str(r)] for r in regions]
    axes[3].bar(regions, errors, color=COLORS['blue'], width=.7)
    axes[3].set_xticks(regions)
    axes[3].set_xlabel('Material-region index')
    axes[3].set_ylabel('Relative L2 difference (%)')
    axes[3].set_title(f"Whole domain: {100 * comparison['normalized_flux_relative_l2']:.3f}%")
    axes[3].grid(axis='y', alpha=.2)
    for ax, letter in zip(axes, 'abcd'):
        label_panel(ax, f'({letter})')
    save(fig, 'case7_openmc_flux_comparison')


def parse_markdown_table(lines, start_marker, end_marker):
    start = next(i for i, line in enumerate(lines) if start_marker in line) + 2
    rows = []
    for line in lines[start:]:
        if end_marker and end_marker in line:
            break
        if not line.startswith('|'):
            if rows:
                break
            continue
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        rows.append(cells)
    return rows


def case10_metrics():
    summary_path = CASE10 / 'SUMMARY_20261007_FINAL.md'
    lines = summary_path.read_text(encoding='utf-8').splitlines()
    large_rows = parse_markdown_table(lines, '| pair | arm | global L2', 'Paired contrasts')
    small_rows = parse_markdown_table(lines, '| pair | objective | global L2', 'Paired contrasts')
    large = []
    for cells in large_rows:
        large.append(dict(pair=int(cells[0]), arm=cells[1], global_l2_pct=float(cells[2]),
                          rod_l2_pct=float(cells[3]), k_error_pct=float(cells[4]),
                          q6_rod_balance_pct=float(cells[5]), rod_residual_rms=float(cells[6]),
                          negative_angular_pct=float(cells[7])))
    small = []
    for cells in small_rows:
        small.append(dict(pair=int(cells[0]), objective=cells[1], global_l2_pct=float(cells[2]),
                          rod_l2_pct=float(cells[3]), k_error_pct=float(cells[4]),
                          rod_residual_rms=float(cells[5]), q4_global_balance_pct=float(cells[6])))
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    for name, rows in (('case10_large_metrics', large), ('case10_small_metrics', small)):
        with (ANALYSIS / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return large, small


def case10_figures():
    large, small = case10_metrics()
    labels = [f"P{r['pair']}-{r['arm']}" for r in large]
    x = np.arange(len(large))
    width = .36
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
    ax = axes[0]
    ax.bar(x - width / 2, [r['global_l2_pct'] for r in large], width,
           label='Whole domain', color=COLORS['blue'])
    ax.bar(x + width / 2, [r['rod_l2_pct'] for r in large], width,
           label='Rod region', color=COLORS['orange'])
    ax.set_xticks(x, labels)
    ax.set_ylabel('Relative L2 error (%)')
    ax.set_ylim(0., 1.38)
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=.2)
    label_panel(ax, '(a)')
    ax = axes[1]
    ax.bar(x - width / 2, np.abs([r['q6_rod_balance_pct'] for r in large]), width,
           label=r'Rod $q_6$ |balance defect|', color=COLORS['green'])
    ax.bar(x + width / 2, [r['negative_angular_pct'] for r in large], width,
           label='Negative angular fraction', color=COLORS['red'])
    ax.set_xticks(x, labels)
    ax.set_ylabel('Percentage / percent of sampled values')
    ax.set_ylim(0., 2.25)
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=.2)
    label_panel(ax, '(b)')
    save(fig, 'case10_large_material_metrics')

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
    x = np.arange(3)
    width = .36
    for offset, objective, color in ((-width / 2, 'integral', COLORS['blue']),
                                     (width / 2, 'differential', COLORS['orange'])):
        rows = [r for r in small if r['objective'] == objective]
        axes[0].bar(x + offset, [r['global_l2_pct'] for r in rows], width,
                    color=color, label=objective.capitalize())
        axes[1].bar(x + offset, [r['rod_residual_rms'] for r in rows], width,
                    color=color, label=objective.capitalize())
    axes[0].set_xticks(x, [f'Pair {i}' for i in range(1, 4)])
    axes[0].set_ylabel('Whole-domain relative L2 error (%)')
    axes[1].set_xticks(x, [f'Pair {i}' for i in range(1, 4)])
    axes[1].set_ylabel('Rod-region transport residual RMS')
    axes[0].set_ylim(0., 12.)
    axes[1].set_ylim(0., .075)
    for ax, letter in zip(axes, 'ab'):
        ax.legend(frameon=False)
        ax.grid(axis='y', alpha=.2)
        label_panel(ax, f'({letter})')
    save(fig, 'case10_fixed_budget_objective_comparison')


def cost_figure():
    data = json.loads((ANALYSIS / 'case7_flops.json').read_text(encoding='utf-8'))
    names = list(data['arms'])
    labels = [n.replace('_', '\n') for n in names]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.2))
    params = [data['arms'][n]['trainable_parameters'] / 1e6 for n in names]
    flops = [data['arms'][n]['pde_derivative_backward_flops_per_angular_input'] / 1e6 for n in names]
    axes[0].bar(x, params, color=[COLORS['orange'] if n.startswith('soft') else COLORS['blue'] for n in names])
    axes[0].set_ylabel('Trainable parameters (millions)')
    axes[1].bar(x, flops, color=[COLORS['orange'] if n.startswith('soft') else COLORS['blue'] for n in names])
    axes[1].set_yscale('log')
    axes[1].set_ylabel('Counted PDE + backward MFLOPs / angular input')
    for ax, letter in zip(axes, 'ab'):
        ax.set_xticks(x, labels, rotation=35, ha='right')
        ax.grid(axis='y', alpha=.2, which='both')
        label_panel(ax, f'({letter})')
    save(fig, 'case7_capacity_and_flops')


def derivative_figure():
    """Verify the implemented transport derivative, without claiming PDE accuracy."""
    path = ANALYSIS / 'case7_derivative_audit_ie_s4_seed3111.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    groups = data['groups']
    steps = [1e-3, 1e-4, 1e-5]
    labels = {
        'bulk': 'Material interior',
        'reflective_layer': 'Reflective layer',
        'vacuum_layer': 'Vacuum layer',
        'reflective_vacuum_overlap': 'Reflective–vacuum overlap',
        'near_material_interface': 'Near material interface',
    }
    colors = [COLORS['blue'], COLORS['orange'], COLORS['green'],
              COLORS['red'], COLORS['purple']]
    summary = {}
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for (name, group), color in zip(groups.items(), colors):
        values = [group['steps'][str(h)]['stream']['relative_l2'] for h in steps]
        ax.loglog(steps, values, marker='o', lw=1.5, ms=5,
                  color=color, label=labels[name])
        summary[name] = {
            'ad_stream_rms': group['ad_stream_rms'],
            'relative_l2_by_step': dict(zip(map(str, steps), values)),
            'observed_order_1e-3_to_1e-4': float(np.log10(values[0] / values[1])),
            'observed_order_1e-4_to_1e-5': float(np.log10(values[1] / values[2])),
            'difference_max_abs_at_1e-5': group['steps']['1e-05']['stream']['difference_max_abs'],
        }
    ax.set_xlabel('Central-difference step size')
    ax.set_ylabel(r'Relative L2 difference in $\Omega\cdot\nabla\psi$')
    ax.grid(alpha=.25, which='both')
    ax.legend(frameon=False, fontsize=8)
    ax.set_title('Automatic differentiation versus finite differences (float64)')
    save(fig, 'case7_derivative_verification')
    (ANALYSIS / 'case7_derivative_summary.json').write_text(json.dumps({
        'source': str(path), 'precision': data['precision'],
        'scope_note': ('Derivative consistency only; this test does not establish a small '
                       'transport-equation residual, physical conservation, or solution accuracy.'),
        'groups': summary,
    }, indent=2), encoding='utf-8')


def hermite_terms_figure():
    data = json.loads((ANALYSIS / 'case7_hermite_weight_term_audit.json').read_text(encoding='utf-8'))
    groups = data['groups']
    names = ['Reflective layer', 'Vacuum layer']
    keys = ['reflective_layer', 'vacuum_layer']
    x = np.arange(2)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    values = [groups[k]['weight_stream_rms'] for k in keys]
    axes[0].bar(x, values, color=[COLORS['orange'], COLORS['green']], width=.58)
    axes[0].set_xticks(x, names)
    axes[0].set_ylabel(r'RMS of weight-derived $\Omega\cdot\nabla$ contribution')
    axes[0].set_title(f"Reflective/vacuum ratio = {data['reflective_to_vacuum_weight_stream_rms_ratio']:.2f}")
    for xi, value in zip(x, values):
        axes[0].annotate(f'{value:.4f}', (xi, value), xytext=(0, 5),
                         textcoords='offset points', ha='center')
    width = .34
    full = [groups[k]['residual_rms'] for k in keys]
    omitted = [groups[k]['residual_without_weight_rms'] for k in keys]
    axes[1].bar(x - width / 2, full, width, label='Complete derivative', color=COLORS['blue'])
    axes[1].bar(x + width / 2, omitted, width, label='Weight term omitted (diagnostic)', color=COLORS['red'])
    axes[1].set_xticks(x, names)
    axes[1].set_ylabel('Angular transport-residual RMS')
    axes[1].legend(frameon=False, fontsize=8)
    for ax, letter in zip(axes, 'ab'):
        ax.grid(axis='y', alpha=.2)
        label_panel(ax, f'({letter})')
    save(fig, 'case7_hermite_weight_terms')


def main():
    reference_convergence()
    openmc_comparison()
    case10_figures()
    cost_figure()
    derivative_figure()
    hermite_terms_figure()


if __name__ == '__main__':
    main()
