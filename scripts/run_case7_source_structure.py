#!/usr/bin/env python3
"""Controlled source-iteration sensitivity and structural ablations for CASE7."""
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
    jobs = []

    def add(name, seeds=(101, 202), **options):
        for seed in seeds:
            jobs.append(dict(name=name, seed=seed, options=options))

    for damping in (.1, .3, .6, 1.0):
        add(f'damping_{damping:.1f}', keff_damping=damping)
    for inner in (20, 50):
        add(f'underconverged_inner_{inner}', inner_epochs=inner)
    for initial in ('linear', 'checkerboard', 'random', 'zeros'):
        add(f'initial_flux_{initial}', phi_init=initial)
    for initial_k in (.5, 1.5):
        add(f'initial_k_{initial_k:.1f}', keff_init=initial_k)
    for samples in (500, 2000):
        add(f'leakage_samples_{samples}', n_leak_sample=samples)
    add('single_fixed_source', n_outer_iters=1)
    add('previous_network_source', phi_old_from_net=True)
    add('without_nodal_interpolation', seeds=(101, 202, 303), nodal_interpolation=False)
    add('without_reflective_mapping', seeds=(101, 202, 303), reflection_form='none')
    add('without_vacuum_correction', seeds=(101, 202, 303), vacuum_form='none')
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--outer', type=int, default=20)
    ap.add_argument('--inner', type=int, default=200)
    ap.add_argument('--n-interior', type=int, default=1000)
    ap.add_argument('--nbc', type=int, default=100)
    ap.add_argument('--leak-repeats', type=int, default=3)
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--retry-delay', type=float, default=30.)
    args = ap.parse_args()
    output = ROOT / 'results' / 'case7_source_structure'
    logs = ROOT / 'logs' / 'case7_source_structure'
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    manifest = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), gpus=args.gpus,
                    outer=args.outer, inner=args.inner, n_interior=args.n_interior,
                    nbc=args.nbc, leak_repeats=args.leak_repeats, jobs=jobs)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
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
            name = f"{job['name']}_seed{job['seed']}"
            opts = dict(job['options'])
            outer = int(opts.pop('n_outer_iters', args.outer))
            inner = int(opts.pop('inner_epochs', args.inner))
            cmd = [str(PYTHON), str(ROOT / 'case7_ablation' / 'train_3d_8region.py'),
                   '--gpus', str(gpu), '--seed', str(job['seed']),
                   '--bc_mode', 'all_hard_buffer', '--vacuum_mode', 'ie',
                   '--angle_method', 'level_symmetric', '--sn_order', '4',
                   '--n_outer_iters', str(outer), '--inner_epochs', str(inner),
                   '--inner_log_freq', '100', '--n_interior', str(args.n_interior),
                   '--n_bc_per_face', str(args.nbc), '--pde_chunk_size', '500',
                   '--n_leak_repeats', str(args.leak_repeats), '--plot_freq', str(outer),
                   '--ref_path', str(ROOT / 'reference_update_20261226' / 'case7_final' / 'case7_openmc_reference.npz'),
                   '--save_dir', str(output), '--run_tag', name]
            for key, value in opts.items():
                if isinstance(value, bool):
                    cmd.append(f"--{'no-' if not value else ''}{key}")
                else:
                    cmd.extend((f'--{key}', str(value)))
            run_dir = output / f"3d_v8_all_hard_buffer_seed{job['seed']}_method_iterative_ie_SN4_{name}"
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
                state[name] = 'complete' if returncode == 0 and (run_dir / 'run.json').exists() else f'failed_{returncode}'
                state[name + '_seconds'] = time.perf_counter() - started
                (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            print(name, state[name], flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in args.gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [key for key, value in state.items() if isinstance(value, str) and value.startswith('failed')]
    (output / 'scheduler_done.json').write_text(json.dumps(dict(state=state, failures=failures), indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'Failed jobs: {failures}')


if __name__ == '__main__':
    main()
