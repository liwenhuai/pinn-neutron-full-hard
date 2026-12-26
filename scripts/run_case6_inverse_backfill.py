#!/usr/bin/env python3
"""Backfill worker for the tail of the CASE6 extended 33-job matrix.

The primary scheduler (GPUs 2/3) walks the queue front-to-back. This worker
claims the LAST N jobs (default: the 6 joint_biased_k trajectories) for the
otherwise idle GPUs 0/1, so the two schedulers never race in practice:

* an O_EXCL claim file per job under <output>/claims_backfill/ is created
  before any training starts (defense in depth);
* the shared skip rule "run.json exists -> complete" applies to both workers,
  so whichever worker finishes a job first makes the other skip it;
* this worker never writes scheduler_state.json / scheduler_done.json, which
  belong to the primary scheduler.

The job tail is far from the primary scheduler's current position: it must
complete ~19 earlier jobs (two GPUs, ~5.5 h each) before reaching these, while
this worker finishes its partition in ~16 h.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from run_case6_inverse_extended import PYTHON, ROOT, make_jobs, write_state

CLAIMED_BY = 'case6_backfill_worker'


def tag_of(job):
    region_tag = '-'.join(map(str, job['regions']))
    return (f"{job['group']}_n{job['noise']:.2f}_m{job['sensors']}_{job['layout']}"
            f"_kb{job['bias']:+.2f}_r{region_tag}_rep{job['rep']}")


def claim(output, claims, job):
    run_dir = output / f"2d_inverse_all_hard_buffer_seed{job['seed']}_char_{tag_of(job)}"
    if (run_dir / 'run.json').exists():
        return None  # already complete; either worker may skip it
    path = claims / f'{tag_of(job)}.json'
    if path.exists():
        record = json.loads(path.read_text(encoding='utf-8'))
        if record.get('claimed_by') != CLAIMED_BY:
            raise RuntimeError(f'Claim conflict on {tag_of(job)}: {record}')
        return run_dir  # my own earlier claim (e.g. after a worker restart)
    record = {'tag': tag_of(job), 'claimed_by': CLAIMED_BY,
              'claimed_unix': time.time(),
              'regions': job['regions'], 'sensors': job['sensors'],
              'layout': job['layout'], 'noise': job['noise'], 'bias': job['bias'],
              'seed': job['seed'], 'rep': job['rep']}
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        json.dump(record, handle, indent=2)
    return run_dir


def worker(gpu, jobs, output, logs, claims, epochs, chunk, max_retries, retry_delay, state, lock):
    for job in jobs:
        tag = tag_of(job)
        try:
            run_dir = claim(output, claims, job)
        except RuntimeError:
            with lock:
                state[tag] = 'claim_conflict'
                write_state(output / 'backfill_state.json', state)
            raise
        if run_dir is None:
            with lock:
                state[tag] = 'skipped_complete'
                write_state(output / 'backfill_state.json', state)
            print(tag, 'skipped_complete', flush=True)
            continue
        init = '0.5' if len(job['regions']) == 1 else '0.5 0.4'
        cmd = [str(PYTHON), str(ROOT / 'case6_inverse' / 'inverse_2d_4region.py'),
               '--gpus', str(gpu), '--seed', str(job['seed']),
               '--ref_path', str(ROOT / 'case6_inverse' / 'sn_2d_reference.npz'),
               '--amp_dtype', 'bf16', '--epochs', str(epochs),
               '--n_interior', '2000', '--n_bc_per_face', '500',
               '--n_leak_sample', '500', '--pde_chunk_size', str(chunk),
               '--sn_order', '8', '--n_measurements', str(job['sensors']),
               '--measurement_layout', job['layout'], '--target_sensor_fraction', '0.1',
               '--noise_level', str(job['noise']), '--keff_bias', str(job['bias']),
               '--infer_regions', *map(str, job['regions']),
               '--nu_sigma_f_init', *init.split(), '--run_tag', tag,
               '--save_dir', str(output), '--log_freq', '100',
               '--save_freq', '200', '--plot_freq', str(epochs + 1)]
        started = time.perf_counter()
        returncode = None
        for attempt in range(max_retries + 1):
            with lock:
                state[tag] = f'running_gpu{gpu}' if attempt == 0 else f'retry_{attempt}_gpu{gpu}'
                write_state(output / 'backfill_state.json', state)
            with (logs / f'{tag}.log').open('a', encoding='utf-8') as log:
                log.write(f'\n[BACKFILL] attempt={attempt + 1} gpu={gpu}; '
                          'inverse_2d_4region.py resumes its latest complete epoch checkpoint\n')
                log.flush()
                process = subprocess.run(cmd, cwd=ROOT, stdout=log,
                                         stderr=subprocess.STDOUT,
                                         env=dict(os.environ, PYTHONUNBUFFERED='1'))
            returncode = process.returncode
            if returncode == 0 and (run_dir / 'run.json').exists():
                break
            if attempt < max_retries:
                time.sleep(retry_delay)
        if returncode == 0 and (run_dir / 'run.json').exists():
            run_path = run_dir / 'run.json'
            record = json.loads(run_path.read_text(encoding='utf-8'))
            record.update(fresh_high_sampling=True, extended_formal_matrix=True,
                          scheduler_attempts=attempt + 1, backfilled=True,
                          pde_samples_distinct_from_measurement_count=True)
            run_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
        state[tag] = ('complete' if returncode == 0 and (run_dir / 'run.json').exists()
                      else f'failed_{returncode}')
        state[tag + '_seconds'] = time.perf_counter() - started
        with lock:
            write_state(output / 'backfill_state.json', state)
        print(tag, state[tag], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--epochs', type=int, default=3000)
    ap.add_argument('--pde-chunk-size', type=int, default=200)
    ap.add_argument('--tail', type=int, default=6,
                    help='Number of tail jobs (from the back of the 33-job queue) to backfill')
    ap.add_argument('--only-tags', nargs='+', default=None,
                    help='Run only these exact run tags (overrides --tail); for surgical reruns')
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--retry-delay', type=float, default=30.)
    args = ap.parse_args()
    if args.epochs != 3000:
        raise ValueError('Extended formal runs require 3000 epochs')

    jobs = make_jobs()  # full 33-job matrix; identical ordering to the primary scheduler
    if args.only_tags:
        wanted = set(args.only_tags)
        tail = [job for job in jobs if tag_of(job) in wanted]
        missing = wanted - {tag_of(job) for job in tail}
        if missing:
            raise ValueError(f'Unknown tags: {sorted(missing)}')
        if not tail:
            raise ValueError('No matching jobs')
    else:
        if args.tail < 1 or args.tail > len(jobs):
            raise ValueError(f'--tail must be in [1, {len(jobs)}]')
        tail = jobs[-args.tail:]
    output = ROOT / 'results' / 'case6_inverse_extended3000'
    logs = ROOT / 'logs' / 'case6_inverse_extended3000'
    claims = output / 'claims_backfill'
    claims.mkdir(parents=True, exist_ok=True)
    state = {}
    lock = threading.Lock()
    # Static partition: consecutive tail jobs alternate across backfill GPUs.
    partitions = [tail[i::len(args.gpus)] for i in range(len(args.gpus))]
    threads = [threading.Thread(target=worker, args=(
        gpu, partition, output, logs, claims, args.epochs, args.pde_chunk_size,
        args.max_retries, args.retry_delay, state, lock)) for gpu, partition in zip(args.gpus, partitions)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [key for key, value in state.items()
                if isinstance(value, str) and value.startswith('failed')]
    write_state(output / 'backfill_done.json',
                dict(state=state, failures=failures, run_count=len(tail),
                     gpus=args.gpus, claimed_by=CLAIMED_BY))
    if failures:
        raise SystemExit(f'Failed backfill jobs: {failures}')


if __name__ == '__main__':
    main()
