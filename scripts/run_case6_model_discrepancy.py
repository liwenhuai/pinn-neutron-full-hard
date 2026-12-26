#!/usr/bin/env python3
"""CASE6 inversion with physical, coupled total/scattering cross-section discrepancies."""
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


def jobs():
    result = []
    for st_bias in (-.05, .05):
        for noise in (0., .05):
            for rep, seed in enumerate((101, 202, 303)):
                result.append(dict(noise=noise, st_bias=st_bias, seed=seed, rep=rep))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--epochs', type=int, default=3000,
                    help='The 1000-epoch screening matrix showed continuing parameter drift; use 3000 for final discrepancy runs.')
    ap.add_argument('--output-root', type=Path,
                    default=ROOT / 'results' / 'case6_model_discrepancy_physical',
                    help='Physical coupled-scaling output; legacy total-only runs use a separate directory.')
    ap.add_argument('--n-interior', type=int, default=2000)
    ap.add_argument('--nbc', type=int, default=500)
    ap.add_argument('--nleak', type=int, default=500)
    ap.add_argument('--max-retries', type=int, default=3,
                    help='Retries for transient worker/CUDA failures; completed runs are never repeated.')
    ap.add_argument('--retry-delay', type=float, default=30.)
    args = ap.parse_args()
    if args.epochs != 3000 or args.n_interior < 2000 or args.nbc < 500 or args.nleak < 500:
        raise ValueError('Formal discrepancy runs require 3000 epochs and high-sampling budgets')
    output = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    logs = ROOT / 'logs' / output.name
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    work = queue.Queue()
    for job in jobs():
        work.put(job)
    state = {}
    lock = threading.Lock()
    manifest = dict(
        epochs=args.epochs, n_interior=args.n_interior, nbc=args.nbc, nleak=args.nleak,
        fresh_training=True, coupled_sigma_t_sigma_s_scaling=True,
        discrepancy=('Inverse-model total and scattering cross sections receive the same '
                     'relative perturbation; synthetic measurements are unchanged.'),
        physical_constraint=('The coupled scaling preserves positivity and sigma_t >= sigma_s, '
                             'including the purely scattering region where sigma_t == sigma_s.'),
        legacy_total_only_results='results/case6_model_discrepancy (exploratory; excluded)',
        jobs=list(work.queue))
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise RuntimeError(f'Existing manifest belongs to a different protocol: {manifest_path}')
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    def worker(gpu):
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            tag = (f"model_st{job['st_bias']:+.2f}_n{job['noise']:.2f}_m64_uniform"
                   f"_rep{job['rep']}")
            cmd = [str(PYTHON), str(ROOT / 'case6_inverse' / 'inverse_2d_4region.py'),
                   '--gpus', str(gpu), '--seed', str(job['seed']),
                   '--ref_path', str(ROOT / 'case6_inverse' / 'sn_2d_reference.npz'),
                   '--amp_dtype', 'bf16', '--epochs', str(args.epochs),
                   '--n_interior', str(args.n_interior), '--n_bc_per_face', str(args.nbc),
                   '--n_leak_sample', str(args.nleak),
                   '--pde_chunk_size', '400', '--sn_order', '8', '--n_measurements', '64',
                   '--measurement_layout', 'uniform', '--noise_level', str(job['noise']),
                   '--sigma_t_model_bias', str(job['st_bias']),
                   '--sigma_s_model_bias', str(job['st_bias']), '--infer_regions', '0',
                   '--nu_sigma_f_init', '0.5', '--run_tag', tag, '--save_dir', str(output),
                   '--log_freq', '100', '--save_freq', '200', '--plot_freq', str(args.epochs + 1)]
            run_dir = output / f"2d_inverse_all_hard_buffer_seed{job['seed']}_char_{tag}"
            if (run_dir / 'run.json').exists():
                with lock:
                    state[tag] = 'skipped_complete'
                work.task_done()
                continue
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
                with (logs / f'{tag}.log').open('a', encoding='utf-8') as log:
                    log.write(f'\n[SCHEDULER] attempt={attempt + 1} gpu={gpu}\n')
                    log.flush()
                    proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          env=dict(os.environ, PYTHONUNBUFFERED='1'))
                returncode = proc.returncode
                if returncode == 0 and (run_dir / 'run.json').exists():
                    break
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
    failures = [k for k, v in state.items() if isinstance(v, str) and v.startswith('failed')]
    (output / 'scheduler_done.json').write_text(json.dumps(dict(state=state, failures=failures), indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'Failed jobs: {failures}')


if __name__ == '__main__':
    main()
