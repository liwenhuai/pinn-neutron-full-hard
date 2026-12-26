#!/usr/bin/env python3
"""Noise, sensor, biased-k, multi-parameter and repeatability matrix for CASE6."""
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


def make_jobs():
    jobs = []

    def add(group, noise=0., sensors=64, layout='uniform', bias=0., regions=(0,)):
        for rep, seed in enumerate((101, 202, 303)):
            jobs.append(dict(group=group, noise=noise, sensors=sensors, layout=layout,
                             bias=bias, regions=list(regions), seed=seed, rep=rep))

    for noise in (0., .01, .05, .10):
        add('noise', noise=noise)
    for sensors in (16, 256):
        add('sensor_count', noise=.05, sensors=sensors)
    for layout in ('random', 'outside_target'):
        add('sensor_layout', noise=.05, layout=layout)
    for bias in (-.05, .05):
        add('biased_k', bias=bias)
    for noise in (0., .05):
        add('multi_parameter', noise=noise, regions=(0, 2))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--epochs', type=int, default=1000)
    ap.add_argument('--n-interior', type=int, default=400)
    ap.add_argument('--nbc', type=int, default=50)
    ap.add_argument('--nleak', type=int, default=50)
    ap.add_argument('--save-freq', type=int, default=200,
                    help='Intermediate checkpoint frequency for safe interruption/resume')
    args = ap.parse_args()
    output = ROOT / 'results' / 'case6_inverse_matrix'
    logs = ROOT / 'logs' / 'case6_inverse_matrix'
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    (output / 'manifest.json').write_text(json.dumps(dict(
        epochs=args.epochs, n_interior=args.n_interior, nbc=args.nbc,
        nleak=args.nleak, jobs=jobs), indent=2), encoding='utf-8')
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
            region_tag = '-'.join(map(str, job['regions']))
            tag = (f"{job['group']}_n{job['noise']:.2f}_m{job['sensors']}_{job['layout']}"
                   f"_kb{job['bias']:+.2f}_r{region_tag}_rep{job['rep']}")
            init = '0.5' if len(job['regions']) == 1 else '0.5 0.4'
            cmd = [str(PYTHON), str(ROOT / 'case6_inverse' / 'inverse_2d_4region.py'),
                   '--gpus', str(gpu), '--seed', str(job['seed']),
                   '--ref_path', str(ROOT / 'case6_inverse' / 'sn_2d_reference.npz'),
                   '--amp_dtype', 'bf16', '--epochs', str(args.epochs),
                   '--n_interior', str(args.n_interior), '--n_bc_per_face', str(args.nbc),
                   '--n_leak_sample', str(args.nleak), '--pde_chunk_size', '400',
                   '--sn_order', '8', '--n_measurements', str(job['sensors']),
                   '--measurement_layout', job['layout'], '--noise_level', str(job['noise']),
                   '--keff_bias', str(job['bias']), '--infer_regions', *map(str, job['regions']),
                   '--nu_sigma_f_init', *init.split(), '--run_tag', tag,
                   '--save_dir', str(output), '--log_freq', '100',
                   '--save_freq', str(args.save_freq), '--plot_freq', str(args.epochs + 1)]
            run_dir = output / f"2d_inverse_all_hard_buffer_seed{job['seed']}_char_{tag}"
            if (run_dir / 'run.json').exists():
                with lock:
                    state[tag] = 'skipped_complete'
                work.task_done()
                continue
            with lock:
                state[tag] = f'running_gpu{gpu}'
            started = time.perf_counter()
            with (logs / f'{tag}.log').open('w', encoding='utf-8') as log:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      env=dict(os.environ, PYTHONUNBUFFERED='1'))
            with lock:
                state[tag] = ('complete' if proc.returncode == 0 and (run_dir / 'run.json').exists()
                              else f'failed_{proc.returncode}')
                state[tag + '_seconds'] = time.perf_counter() - started
                (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            print(tag, state[tag], flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in args.gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [k for k, v in state.items() if isinstance(v, str) and v.startswith('failed')]
    (output / 'scheduler_done.json').write_text(json.dumps(
        dict(state=state, failures=failures), indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'Failed jobs: {failures}')


if __name__ == '__main__':
    main()
