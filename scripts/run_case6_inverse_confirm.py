#!/usr/bin/env python3
"""Fresh high-sampling CASE6 confirmation runs selected from the 1000-epoch screen.

The low-budget matrix remains screening evidence only. These are fresh 3000-epoch
trajectories with 2000 interior points and 500 boundary/leakage samples per face,
not continuations from the low-sampling checkpoints.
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

from run_case6_inverse_matrix import make_jobs

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / '.venv-cu118' / 'Scripts' / 'python.exe'


def selected(job):
    if job['group'] == 'noise' and job['noise'] in (0., .05):
        return True
    if job['group'] == 'sensor_count' and job['sensors'] == 256:
        return True
    if job['group'] == 'biased_k':
        return True
    return job['group'] == 'multi_parameter' and job['noise'] == .05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--epochs', type=int, default=3000)
    ap.add_argument('--n-interior', type=int, default=2000)
    ap.add_argument('--nbc', type=int, default=500)
    ap.add_argument('--nleak', type=int, default=500)
    ap.add_argument('--max-retries', type=int, default=3,
                    help='Retries for transient worker/CUDA failures; completed runs are never repeated.')
    ap.add_argument('--retry-delay', type=float, default=30.)
    args = ap.parse_args()
    if args.epochs != 3000 or args.n_interior < 2000 or args.nbc < 500 or args.nleak < 500:
        raise ValueError('Confirmation requires 3000 epochs, >=2000 interior and >=500 boundary/leakage samples')
    output = ROOT / 'results' / 'case6_inverse_confirm3000'
    logs = ROOT / 'logs' / 'case6_inverse_confirm3000'
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    jobs = [job for job in make_jobs() if selected(job)]
    if len(jobs) != 18:
        raise RuntimeError(f'Expected 18 representative jobs, got {len(jobs)}')
    (output / 'manifest.json').write_text(json.dumps(dict(
        epochs=args.epochs, n_interior=args.n_interior, nbc=args.nbc, nleak=args.nleak,
        run_count=len(jobs), fresh_training=True, resumed_from_screening=False,
        screening_root='case6_inverse_matrix',
        selection='Noise 0/5%, 256 sensors at 5% noise, +/-5% prescribed-k bias, and two-parameter recovery at 5% noise.',
        note='Matching seeds support paired comparisons with screening, but every confirmation run starts a fresh high-sampling trajectory.',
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
            region_tag = '-'.join(map(str, job['regions']))
            tag = (f"{job['group']}_n{job['noise']:.2f}_m{job['sensors']}_{job['layout']}"
                   f"_kb{job['bias']:+.2f}_r{region_tag}_rep{job['rep']}")
            init = '0.5' if len(job['regions']) == 1 else '0.5 0.4'
            run_dir = output / f"2d_inverse_all_hard_buffer_seed{job['seed']}_char_{tag}"
            if (run_dir / 'run.json').exists():
                with lock:
                    state[tag] = 'skipped_complete'
                    (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
                work.task_done()
                continue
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
                   '--save_freq', '200', '--plot_freq', str(args.epochs + 1)]
            with lock:
                state[tag] = f'running_gpu{gpu}'
                (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            started = time.perf_counter()
            returncode = None
            for attempt in range(args.max_retries + 1):
                if attempt:
                    with lock:
                        state[tag] = f'retry_{attempt}_gpu{gpu}'
                        (output / 'scheduler_state.json').write_text(
                            json.dumps(state, indent=2), encoding='utf-8')
                    print(f'{tag} retry {attempt}/{args.max_retries} after returncode {returncode}', flush=True)
                    time.sleep(args.retry_delay)
                # Append so failed attempts and the explicit resume provenance remain auditable.
                with (logs / f'{tag}.log').open('a', encoding='utf-8') as log:
                    log.write(f'\n[SCHEDULER] attempt={attempt + 1} gpu={gpu}\n')
                    log.flush()
                    proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          env=dict(os.environ, PYTHONUNBUFFERED='1'))
                returncode = proc.returncode
                if returncode == 0 and (run_dir / 'run.json').exists():
                    break
            if returncode == 0 and (run_dir / 'run.json').exists():
                run_path = run_dir / 'run.json'
                record = json.loads(run_path.read_text(encoding='utf-8'))
                record.update(fresh_high_sampling=True, screening_reference=str(
                    ROOT / 'results' / 'case6_inverse_matrix' / run_dir.name),
                    high_sampling_scheduler_attempts=attempt + 1)
                run_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
            with lock:
                state[tag] = ('complete' if returncode == 0 and (run_dir / 'run.json').exists()
                               else f'failed_{returncode}')
                state[tag + '_seconds'] = time.perf_counter() - started
                (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            print(tag, state[tag], flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in args.gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [key for key, value in state.items() if isinstance(value, str) and value.startswith('failed')]
    (output / 'scheduler_done.json').write_text(json.dumps(dict(
        state=state, failures=failures,
        run_count=sum(not key.endswith('_seconds') for key in state)), indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'Failed jobs: {failures}')


if __name__ == '__main__':
    main()
