#!/usr/bin/env python3
"""Regenerate only CASE7 figures affected by the OpenMC reference update."""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))

import plot_revision_figures as base
import plot_revision_matrices as matrices

controlled = matrices.load_json(matrices.ANALYSIS / 'case7_controlled_metrics.json')
timing = matrices.load_json(matrices.ANALYSIS / 'case7_timing_metrics.json')
costs = matrices.load_json(matrices.ANALYSIS / 'case7_costs_isolated.json')
reference = matrices.load_json(matrices.ANALYSIS / 'case7_reference_convergence.json')
matrices.require_count(controlled['records'], 104, 'Combined formal CASE7 matrix')
matrices.require_count(timing['records'], 7, 'Isolated CASE7 timing')

base.reference_convergence()
base.openmc_comparison()
matrices.case7_accuracy(controlled)
matrices.case7_soft_optimization(controlled)
matrices.case7_sampling_refinement(controlled)
matrices.case7_source_iteration(controlled)
matrices.case7_structure_and_residuals(controlled)
matrices.case7_cost_accuracy(controlled, timing, costs, reference)

names = [
    'case7_reference_convergence', 'case7_openmc_flux_comparison',
    'case7_controlled_multiseed_accuracy', 'case7_soft_optimization_sensitivity',
    'case7_high_sampling_refinement', 'case7_source_iteration_sensitivity',
    'case7_structural_ablation_and_residuals', 'case7_isolated_cost_accuracy',
]
submission = ROOT / 'revision_submission'
destination = submission / 'figures' if submission.is_dir() else ROOT / 'results' / 'figures'
destination.mkdir(parents=True, exist_ok=True)
copied = []
for name in names:
    for suffix in ('.png', '.pdf'):
        source = ROOT / 'results' / 'figures' / (name + suffix)
        target = destination / source.name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        copied.append(str(target.relative_to(ROOT)))
print('Copied updated figure assets:')
print('\n'.join(copied))
