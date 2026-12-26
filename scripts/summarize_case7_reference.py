#!/usr/bin/env python3
"""Combine independent CASE7 quadrature/mesh convergence and Monte Carlo checks."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results' / 'reference_conservative'


def main():
    records = []
    sources = [
        ('level_symmetric', BASE / 'level_symmetric' / 'summary.json'),
        ('product', BASE / 'product' / 'summary.json'),
        ('product', BASE / 'product_s32' / 'summary.json'),
    ]
    for family, path in sources:
        payload = json.loads(path.read_text(encoding='utf-8'))
        for run in payload['runs']:
            records.append(dict(
                family=family, order=int(run['quadrature']['order']),
                directions=int(run['quadrature']['direction_count']), mesh=int(run['mesh']),
                weight_sum=float(run['quadrature']['weight_sum']),
                moment_x2=float(run['quadrature']['moment_x2']),
                moment_x4=float(run['quadrature'].get('moment_x4', float('nan'))),
                min_abs_component=float(run['quadrature']['min_abs_component']),
                k_eff=float(run['k_eff']), iterations=int(run['iterations']),
                wall_seconds=float(run['wall_seconds']),
                k_balance=float(run['balance']['k_balance']),
                relative_balance_residual=float(run['balance']['relative_balance_residual']),
                conservation_gate_passed=bool(run['conservation_gate_passed']),
                result_path=str(path.parent / (run['name'] + '.npz'))))
    records.sort(key=lambda r: (r['family'], r['order'], r['mesh']))
    import hashlib
    import numpy as np
    reference_path = ROOT / 'reference_update_20261226' / 'case7_final' / 'case7_openmc_reference.npz'
    with np.load(reference_path) as reference:
        openmc_k = float(reference['k_eff'])
        openmc_std = float(reference['keff_std'])
        mesh = [len(reference[key]) for key in ('x', 'y', 'z')]
    pinn_reference = dict(
        method='OpenMC', path=str(reference_path),
        sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        mesh=mesh, k_eff=openmc_k, k_eff_standard_error=openmc_std,
        normalization='Unit arithmetic mean of the scalar-flux field.',
        configuration=('Fresh OpenMC 0.15.0 eigenvalue run: 1,000,000 particles per batch, '
                       '200 batches including 50 inactive batches, seed 20261226, 100-cubed tally. '
                       'XML inputs, MGXS library, statepoint, run log, voxel-wise standard deviations, '
                       'and SHA-256 provenance are retained.'))
    highest = next(r for r in records if r['family'] == 'product' and r['order'] == 32 and r['mesh'] == 80)
    for r in records:
        r['k_minus_openmc_pcm'] = (r['k_eff'] - openmc_k) / openmc_k * 1e5
        r['k_minus_s32_mesh80_pcm'] = (r['k_eff'] - highest['k_eff']) / highest['k_eff'] * 1e5
        r['power_balance_absolute_gap'] = abs(r['k_eff'] - r['k_balance'])
    finest_product = sorted((r for r in records if r['family'] == 'product' and r['mesh'] == 80),
                            key=lambda r: r['order'])
    angular_steps = []
    for lower, higher in zip(finest_product, finest_product[1:]):
        angular_steps.append(dict(lower_order=lower['order'], higher_order=higher['order'],
                                  delta_k=higher['k_eff'] - lower['k_eff'],
                                  relative_change_pcm=(higher['k_eff'] - lower['k_eff']) / higher['k_eff'] * 1e5))
    mesh_steps = []
    for order in sorted({r['order'] for r in records if r['family'] == 'product'}):
        sequence = sorted((r for r in records if r['family'] == 'product' and r['order'] == order),
                          key=lambda r: r['mesh'])
        for coarse, fine in zip(sequence, sequence[1:]):
            mesh_steps.append(dict(order=order, coarse_mesh=coarse['mesh'], fine_mesh=fine['mesh'],
                                   delta_k=fine['k_eff'] - coarse['k_eff'],
                                   relative_change_pcm=(fine['k_eff'] - coarse['k_eff']) / fine['k_eff'] * 1e5))
    assert all(r['conservation_gate_passed'] and r['power_balance_absolute_gap'] <= 1e-6 for r in records)
    result = dict(openmc_k_eff=openmc_k, pinn_reference=pinn_reference, selected_reference=highest,
                  records=records, angular_steps_mesh80=angular_steps, mesh_steps=mesh_steps,
                  interpretation=('The OpenMC 100-cubed solution is the reference for PINN eigenvalue and flux errors. '
                                  'Product-S32 on the 80-cubed mesh provides independent deterministic angular/spatial '
                                  'convergence and neutron-conservation checks; its remaining differences from OpenMC '
                                  'are reported rather than claimed to be zero.'))
    out = ROOT / 'results' / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'case7_reference_convergence.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    fields = ['family', 'order', 'directions', 'mesh', 'weight_sum', 'moment_x2', 'moment_x4',
              'min_abs_component', 'k_eff', 'k_balance', 'power_balance_absolute_gap',
              'relative_balance_residual', 'k_minus_openmc_pcm', 'k_minus_s32_mesh80_pcm',
              'iterations', 'wall_seconds', 'conservation_gate_passed', 'result_path']
    with (out / 'case7_reference_convergence.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: r[key] for key in fields} for r in records])
    print('Selected reference:', highest['k_eff'])
    print('Angular steps:', angular_steps)
    print('S32 mesh steps:', [s for s in mesh_steps if s['order'] == 32])
    print('All', len(records), 'reference runs passed conservation gates.')


if __name__ == '__main__':
    main()
