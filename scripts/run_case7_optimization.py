#!/usr/bin/env python3
"""Soft-baseline sampling-density and learning-rate sensitivity for CASE7."""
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
    result = []
    options = {
        # 25 is retained only as a previously computed under-resolved diagnostic.
        'soft_nbc25': dict(n_bc_per_face=25),
        'soft_nbc400': dict(n_bc_per_face=400),
        'soft_nbc1000': dict(n_bc_per_face=1000),
        'soft_nbc2000': dict(n_bc_per_face=2000),
        'soft_nbc4000': dict(n_bc_per_face=4000),
        'soft_joint1000': dict(n_bc_per_face=1000, n_interior=4000),
        'soft_joint2000': dict(n_bc_per_face=2000, n_interior=8000),
        'soft_joint4000': dict(n_bc_per_face=4000, n_interior=16000),
        'soft_lr0.0003': dict(lr=3e-4),
        'soft_lr0.003': dict(lr=3e-3),
    }
    for name, opts in options.items():
        for seed in (101, 202, 303):
            result.append(dict(name=f'{name}_seed{seed}', seed=seed, options=opts))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--outer', type=int, default=20)
    ap.add_argument('--inner', type=int, default=200)
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--retry-delay', type=float, default=30.)
    args = ap.parse_args()
    output = ROOT / 'results' / 'case7_optimization20'
    logs = ROOT / 'logs' / 'case7_optimization20'
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    (output / 'manifest.json').write_text(json.dumps(dict(
        outer=args.outer, inner=args.inner, default_n_interior=1000,
        note=('Hard-model BC/interface sample count is not varied because its hard losses are identically zero. '
              'soft_nbc25 is an under-resolved diagnostic, not a primary sampling-convergence arm. '
              'soft_nbc400/1000/2000/4000 isolate boundary sampling at 1000 interior points; '
              'soft_joint1000/2000/4000 use 4000/8000/16000 interior points for joint refinement. '
              'The 4000-level runs were added after the 2000-level results did not establish convergence.'),
        primary_sampling_arms=['soft_nbc400', 'soft_nbc1000', 'soft_nbc2000', 'soft_nbc4000'],
        joint_refinement_arms=['soft_nbc400', 'soft_joint1000', 'soft_joint2000', 'soft_joint4000'],
        jobs=jobs), indent=2), encoding='utf-8')
    work = queue.Queue()
    for job in jobs:
        work.put(job)
    state = {}
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            name = job['name']
            opts = job['options']
            cmd = [str(PYTHON), str(ROOT / 'case7_training' / 'train_3d_8region.py'),
                   '--gpus', str(gpu), '--seed', str(job['seed']), '--bc_mode', 'all_soft',
                   '--n_outer_iters', str(args.outer), '--inner_epochs', str(args.inner),
                   '--inner_log_freq', '100', '--n_interior', str(opts.get('n_interior', 1000)),
                   '--n_bc_per_face', str(opts.get('n_bc_per_face', 100)),
                   '--pde_chunk_size', '500', '--plot_freq', str(args.outer),
                   '--ref_path', str(ROOT / 'reference_update_20261226' / 'case7_final' / 'case7_openmc_reference.npz'),
                   '--save_dir', str(output), '--run_tag', name]
            if 'lr' in opts:
                cmd.extend(('--lr', str(opts['lr'])))
            run_dir = output / f"3d_v8_all_soft_seed{job['seed']}_method_iterative_char_SN4_{name}"
            if (run_dir / 'run.json').exists():
                with lock:
                    state[name] = 'skipped_complete'
                work.task_done()
                continue
            with lock:
                state[name] = f'running_gpu{gpu}'
                (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            started = time.perf_counter()
            returncode = None
            for attempt in range(args.max_retries + 1):
                attempt_cmd = list(cmd)
                checkpoints = []
                latest = None
                for path in run_dir.glob('*_outer_*.pt'):
                    match = re.search(r'_outer_(\d+)\.pt$', path.name)
                    if match:
                        checkpoints.append((int(match.group(1)), path))
                if checkpoints:
                    outer_done, latest = max(checkpoints, key=lambda item: item[0])
                    attempt_cmd.extend(('--resume', str(latest)))
                if attempt:
                    with lock:
                        state[name] = f'retry_{attempt}_gpu{gpu}'
                        (output / 'scheduler_state.json').write_text(
                            json.dumps(state, indent=2), encoding='utf-8')
                    print(f'{name} retry {attempt}/{args.max_retries} after returncode {returncode}', flush=True)
                    time.sleep(args.retry_delay)
                with (logs / f'{name}.log').open('a', encoding='utf-8') as log:
                    resume_note = f' resume={latest}' if checkpoints else ' fresh_start=true'
                    log.write(f'\n[SCHEDULER] attempt={attempt + 1} gpu={gpu}{resume_note}\n')
                    log.flush()
                    proc = subprocess.run(attempt_cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          env=dict(os.environ, PYTHONUNBUFFERED='1'))
                returncode = proc.returncode
                if returncode == 0 and (run_dir / 'run.json').exists():
                    break
            with lock:
                state[name] = ('complete' if returncode == 0 and (run_dir / 'run.json').exists()
                               else f'failed_{returncode}')
                state[name + '_seconds'] = time.perf_counter() - started
                (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            print(name, state[name], flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in args.gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [k for k, v in state.items() if isinstance(v, str) and v.startswith('failed')]
    (output / 'scheduler_done.json').write_text(json.dumps(dict(state=state, failures=failures), indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'Failed jobs: {failures}')


if __name__ == '__main__':
    main()
