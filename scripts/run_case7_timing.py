#!/usr/bin/env python3
"""Sequential, one-GPU CASE7 timing runs; excluded from statistical accuracy pools."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from run_case7_controlled import experiments

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / '.venv-cu118' / 'Scripts' / 'python.exe'
TIMING_ARMS = ('hard_ie_original', 'hard_char_original', 'hard_ie_discrete_additive',
               'hard_ie_discrete_multiplicative', 'soft_original', 'soft_wide_matched',
               'hard_ie_narrow_matched')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--outer', type=int, default=20)
    ap.add_argument('--inner', type=int, default=200)
    args = ap.parse_args()
    output = ROOT / 'results' / 'case7_timing_isolated'
    logs = ROOT / 'logs' / 'case7_timing_isolated'
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    jobs = [dict(job) for job in experiments()
            if job['seed'] == 101 and job['name'] in TIMING_ARMS]
    jobs.sort(key=lambda job: TIMING_ARMS.index(job['name']))
    (output / 'manifest.json').write_text(json.dumps(dict(
        purpose='Sequential one-GPU timing and reproducibility checks; not additional accuracy replicates.',
        gpu=args.gpu, outer=args.outer, inner=args.inner, jobs=jobs), indent=2), encoding='utf-8')
    state = {}
    for job in jobs:
        name = f"{job['name']}_seed{job['seed']}"
        opts = job['options']
        cmd = [str(PYTHON), str(ROOT / 'case7_training' / 'train_3d_8region.py'),
               '--gpus', str(args.gpu), '--seed', str(job['seed']),
               '--n_outer_iters', str(args.outer), '--inner_epochs', str(args.inner),
               '--inner_log_freq', '100', '--n_interior', '1000', '--n_bc_per_face', '100',
               '--pde_chunk_size', '500', '--plot_freq', str(args.outer),
               '--ref_path', str(ROOT / 'reference_update_20261226' / 'case7_final' / 'case7_openmc_reference.npz'),
               '--save_dir', str(output), '--run_tag', name]
        for key, value in opts.items():
            if isinstance(value, bool):
                if value:
                    cmd.append(f'--{key}')
            else:
                cmd.extend((f'--{key}', str(value)))
        run_dir = output / (f"3d_v8_{opts.get('bc_mode', 'all_soft')}_seed{job['seed']}"
                            f"_method_iterative_{opts.get('vacuum_mode', 'char')}_SN4_{name}")
        if (run_dir / 'run.json').exists():
            state[name] = 'skipped_complete'
            continue
        state[name] = 'running'
        (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
        started = time.perf_counter()
        with (logs / f'{name}.log').open('w', encoding='utf-8') as log:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PYTHONUNBUFFERED='1'))
        state[name] = 'complete' if proc.returncode == 0 and (run_dir / 'run.json').exists() else f'failed_{proc.returncode}'
        state[name + '_seconds'] = time.perf_counter() - started
        (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
        print(name, state[name], flush=True)
        if proc.returncode != 0:
            break
    failures = [key for key, value in state.items()
                if isinstance(value, str) and value.startswith('failed')]
    (output / 'scheduler_done.json').write_text(json.dumps(dict(state=state, failures=failures), indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'Failed timing runs: {failures}')


if __name__ == '__main__':
    main()
