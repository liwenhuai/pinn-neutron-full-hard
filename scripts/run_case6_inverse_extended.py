#!/usr/bin/env python3
"""Formal high-measurement CASE6 joint-inversion and nonuniform-sensor matrix.

This is a staged, non-full-factorial design. Every trajectory uses 3000 fresh
epochs (with checkpoint resume on failure), 2000 PDE interior points and 500
boundary/leakage samples per face. Measurement count is a separate variable.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / '.venv-cu118' / 'Scripts' / 'python.exe'


def make_jobs(groups=None):
    jobs = []

    def add(group, *, regions, sensors=512, layout='uniform', noise=.05, bias=0.):
        for rep, seed in enumerate((101, 202, 303)):
            jobs.append(dict(group=group, regions=list(regions), sensors=sensors,
                             layout=layout, noise=noise, bias=bias, seed=seed, rep=rep))

    # Single-unknown controls at hundreds/thousands of sensors.
    add('single_sensor_count', regions=(0,), sensors=512)
    add('single_sensor_count', regions=(0,), sensors=2048)
    add('single_nonuniform', regions=(0,), layout='target_sparse')
    add('single_nonuniform', regions=(0,), layout='outside_inferred')

    # Joint recovery: noise-free identifiability, sensor density and coverage.
    add('joint_noise', regions=(0, 2), noise=0.)
    add('joint_sensor_count', regions=(0, 2), sensors=512)
    add('joint_sensor_count', regions=(0, 2), sensors=2048)
    add('joint_nonuniform', regions=(0, 2), layout='target_sparse')
    add('joint_nonuniform', regions=(0, 2), layout='outside_inferred')

    # Interactions not covered by the earlier one-factor-at-a-time matrix.
    add('joint_biased_k', regions=(0, 2), bias=-.05)
    add('joint_biased_k', regions=(0, 2), bias=.05)

    # Separate high-value extension: distinguish sensor coverage from noise.
    # The original 33-job matrix remains unchanged when no subset is selected.
    if groups and 'joint_noisefree_coverage' in groups:
        add('joint_noisefree_coverage', regions=(0, 2), noise=0., layout='target_sparse')
        add('joint_noisefree_coverage', regions=(0, 2), noise=0., layout='outside_inferred')
    if groups:
        jobs = [job for job in jobs if job['group'] in groups]
    return jobs


def write_state(path, state):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--epochs', type=int, default=3000)
    ap.add_argument('--n-interior', type=int, default=2000)
    ap.add_argument('--nbc', type=int, default=500)
    ap.add_argument('--nleak', type=int, default=500)
    ap.add_argument('--pde-chunk-size', type=int, default=200,
                    help='Computational chunk only; does not change the number of PDE samples')
    ap.add_argument('--job-groups', nargs='+', default=None,
                    choices=['joint_noisefree_coverage'],
                    help='Optional extension subset; omit for the original 33-job matrix')
    ap.add_argument('--output-name', default='case6_inverse_extended3000',
                    help='Separate output directory name; the original 33-job matrix keeps its default')
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--retry-delay', type=float, default=30.)
    args = ap.parse_args()
    if args.epochs != 3000 or args.n_interior < 2000 or args.nbc < 500 or args.nleak < 500:
        raise ValueError('Extended formal runs require 3000 epochs and high PDE/boundary sampling')
    jobs = make_jobs(args.job_groups)
    expected_jobs = 6 if args.job_groups == ['joint_noisefree_coverage'] else 33
    if len(jobs) != expected_jobs:
        raise RuntimeError(f'Expected {expected_jobs} staged jobs, got {len(jobs)}')
    if args.job_groups and args.output_name == 'case6_inverse_extended3000':
        raise ValueError('Extension job subsets require a separate output-name')
    output = ROOT / 'results' / args.output_name
    logs = ROOT / 'logs' / args.output_name
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        created=time.strftime('%Y-%m-%d %H:%M:%S'), gpus=args.gpus,
        epochs=args.epochs, n_interior=args.n_interior, nbc=args.nbc, nleak=args.nleak,
        pde_chunk_size=args.pde_chunk_size, run_count=len(jobs), fresh_training=True,
        staged_non_full_factorial=True, target_sparse_fraction=.1,
        selected_job_groups=args.job_groups or 'original_33_job_matrix',
        measurement_protocol=('512 and 2048 sensors are the primary density levels. target_sparse places '
                              '10% of sensors in the union of inferred regions; outside_inferred places none.'),
        diagnostic_protocol=('Fixed-network local objective profiles on a +/-5% fractional parameter grid, '
                             'using fixed PDE points and common leakage random numbers; report Hessian curvature.'),
        previous_results_unmodified=['results/case6_inverse_confirm3000',
                                     'results/case6_model_discrepancy_physical'],
        jobs=jobs)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        comparable = {k: v for k, v in old.items() if k not in ('created', 'gpus')}
        # Manifests written before --job-groups existed lack this key; they are
        # by construction the original 33-job matrix (the jobs list below is
        # the authoritative protocol check).
        comparable.setdefault('selected_job_groups', 'original_33_job_matrix')
        current = {k: v for k, v in manifest.items() if k not in ('created', 'gpus')}
        if comparable != current:
            raise RuntimeError('Existing extended-inverse manifest belongs to another protocol')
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
            region_tag = '-'.join(map(str, job['regions']))
            tag = (f"{job['group']}_n{job['noise']:.2f}_m{job['sensors']}_{job['layout']}"
                   f"_kb{job['bias']:+.2f}_r{region_tag}_rep{job['rep']}")
            init = '0.5' if len(job['regions']) == 1 else '0.5 0.4'
            run_dir = output / f"2d_inverse_all_hard_buffer_seed{job['seed']}_char_{tag}"
            if (run_dir / 'run.json').exists():
                with lock:
                    state[tag] = 'skipped_complete'
                    write_state(state_path, state)
                work.task_done()
                continue
            cmd = [str(PYTHON), str(ROOT / 'case6_inverse' / 'inverse_2d_4region.py'),
                   '--gpus', str(gpu), '--seed', str(job['seed']),
                   '--ref_path', str(ROOT / 'case6_inverse' / 'sn_2d_reference.npz'),
                   '--amp_dtype', 'bf16', '--epochs', str(args.epochs),
                   '--n_interior', str(args.n_interior), '--n_bc_per_face', str(args.nbc),
                   '--n_leak_sample', str(args.nleak), '--pde_chunk_size', str(args.pde_chunk_size),
                   '--sn_order', '8', '--n_measurements', str(job['sensors']),
                   '--measurement_layout', job['layout'], '--target_sensor_fraction', '0.1',
                   '--noise_level', str(job['noise']), '--keff_bias', str(job['bias']),
                   '--infer_regions', *map(str, job['regions']),
                   '--nu_sigma_f_init', *init.split(), '--run_tag', tag,
                   '--save_dir', str(output), '--log_freq', '100',
                   '--save_freq', '200', '--plot_freq', str(args.epochs + 1)]
            started = time.perf_counter()
            returncode = None
            for attempt in range(args.max_retries + 1):
                with lock:
                    state[tag] = f'running_gpu{gpu}' if attempt == 0 else f'retry_{attempt}_gpu{gpu}'
                    write_state(state_path, state)
                with (logs / f'{tag}.log').open('a', encoding='utf-8') as log:
                    log.write(f'\n[SCHEDULER] attempt={attempt + 1} gpu={gpu}; '
                              'inverse_2d_4region.py resumes its latest complete epoch checkpoint\n')
                    log.flush()
                    process = subprocess.run(cmd, cwd=ROOT, stdout=log,
                                             stderr=subprocess.STDOUT,
                                             env=dict(os.environ, PYTHONUNBUFFERED='1'))
                returncode = process.returncode
                if returncode == 0 and (run_dir / 'run.json').exists():
                    break
                if attempt < args.max_retries:
                    time.sleep(args.retry_delay)
            if returncode == 0 and (run_dir / 'run.json').exists():
                run_path = run_dir / 'run.json'
                record = json.loads(run_path.read_text(encoding='utf-8'))
                record.update(fresh_high_sampling=True, extended_formal_matrix=True,
                              scheduler_attempts=attempt + 1,
                              pde_samples_distinct_from_measurement_count=True)
                run_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
            with lock:
                state[tag] = ('complete' if returncode == 0 and (run_dir / 'run.json').exists()
                              else f'failed_{returncode}')
                state[tag + '_seconds'] = time.perf_counter() - started
                write_state(state_path, state)
            print(tag, state[tag], flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in args.gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [key for key, value in state.items() if isinstance(value, str) and value.startswith('failed')]
    write_state(output / 'scheduler_done.json',
                dict(state=state, failures=failures, run_count=len(jobs)))
    if failures:
        raise SystemExit(f'Failed jobs: {failures}')


if __name__ == '__main__':
    main()
