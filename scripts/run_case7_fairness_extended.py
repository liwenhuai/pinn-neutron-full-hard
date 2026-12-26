#!/usr/bin/env python3
"""Extend CASE7 fair-comparison arms to five seeds and confirm soft-budget sensitivity.

Existing controlled20 runs are immutable. This matrix adds only fresh seeds and
fresh trajectories, with the same physics, sampling and outer-source protocol.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / '.venv-cu118' / 'Scripts' / 'python.exe'


def make_jobs():
    arms = {
        'hard_ie_original': dict(bc_mode='all_hard_buffer', vacuum_mode='ie'),
        'soft_original': dict(bc_mode='all_soft'),
        'soft_wide_matched': dict(bc_mode='all_soft', n_hidden=484),
        'hard_ie_narrow_matched': dict(bc_mode='all_hard_buffer', vacuum_mode='ie', n_hidden=132),
        'soft_w20': dict(bc_mode='all_soft', w_bc=20., w_if=20.),
        'soft_norm': dict(bc_mode='all_soft', w_norm=1.),
        'soft_wide_inner400': dict(bc_mode='all_soft', n_hidden=484, inner_epochs=400),
    }
    jobs = []
    for name in ('hard_ie_original', 'soft_original', 'soft_wide_matched',
                 'hard_ie_narrow_matched', 'soft_w20', 'soft_norm'):
        for seed in (404, 505):
            jobs.append(dict(name=name, seed=seed, options=arms[name]))
    # Previous measured wall times motivate 400 inner epochs as a conservative
    # soft-budget confirmation. Actual time/FLOPs are reported, not assumed equal.
    for seed in (101, 202, 303):
        jobs.append(dict(name='soft_wide_inner400', seed=seed, options=arms['soft_wide_inner400']))
    return jobs


def write_state(path, state):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--outer', type=int, default=20)
    ap.add_argument('--n-interior', type=int, default=1000)
    ap.add_argument('--nbc', type=int, default=100)
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--retry-delay', type=float, default=30.)
    args = ap.parse_args()
    if args.outer != 20 or args.n_interior != 1000 or args.nbc != 100:
        raise ValueError('Extended fairness runs must retain the controlled20 sampling protocol')
    output = ROOT / 'results' / 'case7_fairness_extended'
    logs = ROOT / 'logs' / 'case7_fairness_extended'
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    if len(jobs) != 15:
        raise RuntimeError(f'Expected 15 fresh jobs, got {len(jobs)}')
    manifest = dict(
        created=time.strftime('%Y-%m-%d %H:%M:%S'), gpus=args.gpus,
        outer=args.outer, n_interior=args.n_interior, nbc=args.nbc,
        existing_results_unmodified='results/case7_controlled20',
        fresh_seeds=(404, 505), jobs=jobs,
        budget_note=('soft_wide_inner400 doubles the inner optimization budget. It is a conservative '
                     'wall-clock-budget confirmation, not an a-priori claim of exact FLOP equality.'),
        parameter_matching=dict(hard_ie_original=4008987, soft_wide_matched=4011400,
                                soft_original=1187848, hard_ie_narrow_matched=1183275),
        statistical_note='Five-seed collapse fractions and Student-t intervals remain descriptive.'
    )
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        comparable = {k: v for k, v in old.items() if k not in ('created', 'gpus')}
        current = {k: v for k, v in manifest.items() if k not in ('created', 'gpus')}
        if comparable != current:
            raise RuntimeError('Existing extended-fairness manifest belongs to another protocol')
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    work = queue.Queue()
    for job in jobs:
        work.put(job)
    state = {}
    lock = threading.Lock()
    state_path = output / 'scheduler_state.json'

    def worker(gpu):
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            opts = dict(job['options'])
            inner = int(opts.pop('inner_epochs', 200))
            name = f"{job['name']}_seed{job['seed']}"
            run_dir = output / (
                f"3d_v8_{opts.get('bc_mode', 'all_soft')}_seed{job['seed']}_method_iterative_"
                f"{opts.get('vacuum_mode', 'char')}_SN4_{name}")
            if (run_dir / 'run.json').exists():
                with lock:
                    state[name] = 'skipped_complete'
                    write_state(state_path, state)
                work.task_done()
                continue
            cmd = [str(PYTHON), str(ROOT / 'case7_training' / 'train_3d_8region.py'),
                   '--gpus', str(gpu), '--seed', str(job['seed']),
                   '--n_outer_iters', str(args.outer), '--inner_epochs', str(inner),
                   '--inner_log_freq', '100', '--n_interior', str(args.n_interior),
                   '--n_bc_per_face', str(args.nbc), '--pde_chunk_size', '500',
                   '--plot_freq', str(args.outer),
                   '--ref_path', str(ROOT / 'reference_update_20261226' / 'case7_final' / 'case7_openmc_reference.npz'),
                   '--save_dir', str(output), '--run_tag', name]
            for key, value in opts.items():
                if isinstance(value, bool):
                    if value:
                        cmd.append(f'--{key}')
                else:
                    cmd.extend((f'--{key}', str(value)))
            started = time.perf_counter()
            returncode = None
            for attempt in range(args.max_retries + 1):
                attempt_cmd = list(cmd)
                checkpoints = []
                for path in run_dir.glob('*_outer_*.pt'):
                    match = re.search(r'_outer_(\d+)\.pt$', path.name)
                    if match:
                        checkpoints.append((int(match.group(1)), path))
                latest = max(checkpoints, key=lambda item: item[0])[1] if checkpoints else None
                if latest is not None:
                    attempt_cmd.extend(('--resume', str(latest)))
                with lock:
                    state[name] = f'running_gpu{gpu}' if attempt == 0 else f'retry_{attempt}_gpu{gpu}'
                    write_state(state_path, state)
                with (logs / f'{name}.log').open('a', encoding='utf-8') as log:
                    log.write(f'\n[SCHEDULER] attempt={attempt + 1} gpu={gpu} resume={latest}\n')
                    log.flush()
                    process = subprocess.run(attempt_cmd, cwd=ROOT, stdout=log,
                                             stderr=subprocess.STDOUT,
                                             env=dict(os.environ, PYTHONUNBUFFERED='1'))
                returncode = process.returncode
                if returncode == 0 and (run_dir / 'run.json').exists():
                    break
                if attempt < args.max_retries:
                    time.sleep(args.retry_delay)
            with lock:
                state[name] = ('complete' if returncode == 0 and (run_dir / 'run.json').exists()
                               else f'failed_{returncode}')
                state[name + '_seconds'] = time.perf_counter() - started
                write_state(state_path, state)
            print(name, state[name], flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in args.gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [key for key, value in state.items() if isinstance(value, str) and value.startswith('failed')]
    write_state(output / 'scheduler_done.json', dict(state=state, failures=failures, run_count=len(jobs)))
    if failures:
        raise SystemExit(f'Failed jobs: {failures}')


if __name__ == '__main__':
    main()
