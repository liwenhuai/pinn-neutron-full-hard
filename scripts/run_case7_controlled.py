#!/usr/bin/env python3
"""Run the controlled CASE7 capacity/loss/boundary ablation matrix."""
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


def experiments():
    arms = {
        'hard_ie_original': dict(bc_mode='all_hard_buffer', vacuum_mode='ie'),
        'hard_char_original': dict(bc_mode='all_hard_buffer', vacuum_mode='char'),
        'hard_ie_discrete_additive': dict(bc_mode='all_hard_buffer', vacuum_mode='ie', vacuum_indicator='discrete'),
        'hard_ie_discrete_multiplicative': dict(bc_mode='all_hard_buffer', vacuum_mode='ie', vacuum_indicator='discrete', vacuum_form='multiplicative'),
        'soft_original': dict(bc_mode='all_soft'),
        'soft_wide_matched': dict(bc_mode='all_soft', n_hidden=484),
        'hard_ie_narrow_matched': dict(bc_mode='all_hard_buffer', vacuum_mode='ie', n_hidden=132),
        'soft_w20': dict(bc_mode='all_soft', w_bc=20., w_if=20.),
        'soft_w2000': dict(bc_mode='all_soft', w_bc=2000., w_if=2000.),
        'soft_norm': dict(bc_mode='all_soft', w_norm=1.),
        'soft_adaptive': dict(bc_mode='all_soft', adaptive_balance=True),
    }
    out = []
    order = ['hard_ie_original', 'soft_original', 'hard_char_original', 'soft_wide_matched',
             'hard_ie_narrow_matched', 'hard_ie_discrete_additive', 'hard_ie_discrete_multiplicative',
             'soft_w20', 'soft_w2000', 'soft_norm', 'soft_adaptive']
    for name in order:
        opts = arms[name]
        for seed in (101, 202, 303):
            out.append(dict(name=name, seed=seed, options=opts))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--outer', type=int, default=20)
    ap.add_argument('--inner', type=int, default=200)
    ap.add_argument('--n-interior', type=int, default=1000)
    ap.add_argument('--nbc', type=int, default=100)
    args = ap.parse_args()
    output = ROOT / 'results' / 'case7_controlled20'
    logs = ROOT / 'logs' / 'case7_controlled20'
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    jobs = experiments()
    manifest = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), gpus=args.gpus,
                    outer=args.outer, inner=args.inner, n_interior=args.n_interior,
                    nbc=args.nbc, jobs=jobs)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    work = queue.Queue()
    for job in jobs:
        work.put(job)
    lock = threading.Lock()
    state = {}

    def worker(gpu):
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            name = f"{job['name']}_seed{job['seed']}"
            tag = name
            cmd = [str(PYTHON), str(ROOT / 'case7_training' / 'train_3d_8region.py'),
                   '--gpus', str(gpu), '--seed', str(job['seed']),
                   '--n_outer_iters', str(args.outer), '--inner_epochs', str(args.inner),
                   '--inner_log_freq', '100', '--n_interior', str(args.n_interior),
                   '--n_bc_per_face', str(args.nbc), '--pde_chunk_size', '500',
                   '--plot_freq', str(args.outer), '--ref_path', str(ROOT / 'reference_update_20261226' / 'case7_final' / 'case7_openmc_reference.npz'),
                   '--save_dir', str(output), '--run_tag', tag]
            for key, value in job['options'].items():
                if isinstance(value, bool):
                    if value:
                        cmd.append(f'--{key}')
                else:
                    cmd.extend((f'--{key}', str(value)))
            run_dir = output / f"3d_v8_{job['options'].get('bc_mode', 'all_soft')}_seed{job['seed']}_method_iterative_{job['options'].get('vacuum_mode', 'char')}_SN4_{tag}"
            if (run_dir / 'run.json').exists():
                with lock:
                    state[name] = 'skipped_complete'
                work.task_done()
                continue
            with lock:
                state[name] = f'running_gpu{gpu}'
                (output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            started = time.perf_counter()
            with (logs / f'{name}.log').open('w', encoding='utf-8') as log:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      env=dict(os.environ, PYTHONUNBUFFERED='1'))
            with lock:
                state[name] = ('complete' if proc.returncode == 0 and (run_dir / 'run.json').exists()
                               else f'failed_{proc.returncode}')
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
    (output / 'scheduler_done.json').write_text(json.dumps(
        dict(state=state, failures=failures), indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'Failed jobs: {failures}')


if __name__ == '__main__':
    main()
