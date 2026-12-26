#!/usr/bin/env python3
"""Run full boundary/nonnegativity audits for every controlled hard checkpoint."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import threading

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / '.venv-cu118' / 'Scripts' / 'python.exe'
ARMS = ('hard_ie_original', 'hard_char_original',
        'hard_ie_discrete_additive', 'hard_ie_discrete_multiplicative')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', type=Path, default=ROOT / 'results' / 'case7_controlled20')
    ap.add_argument('--output', type=Path, default=ROOT / 'results' / 'formal_boundary_audit')
    ap.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logs = ROOT / 'logs' / 'formal_boundary_audit'
    logs.mkdir(parents=True, exist_ok=True)
    work = queue.Queue()
    for run_file in sorted(args.run_root.glob('*/run.json')):
        run = json.loads(run_file.read_text(encoding='utf-8'))
        tag = run['args'].get('run_tag', run_file.parent.name)
        if not any(tag.startswith(arm + '_seed') for arm in ARMS):
            continue
        checkpoints = list(run_file.parent.glob('*final_ckpt.pt'))
        if len(checkpoints) != 1:
            raise RuntimeError(f'Expected one final checkpoint in {run_file.parent}, got {checkpoints}')
        work.put((tag, checkpoints[0]))
    state, summaries = {}, {}
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                tag, checkpoint = work.get_nowait()
            except queue.Empty:
                return
            output = args.output / f'{tag}.json'
            cmd = [str(PYTHON), str(ROOT / 'scripts' / 'audit_case7_revision.py'),
                   '--checkpoint', str(checkpoint), '--output', str(output), '--gpu', str(gpu)]
            with (logs / f'{tag}.log').open('w', encoding='utf-8') as log:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      env=dict(os.environ, PYTHONUNBUFFERED='1'))
            with lock:
                state[tag] = 'complete' if proc.returncode == 0 and output.exists() else f'failed_{proc.returncode}'
                if proc.returncode == 0 and output.exists():
                    data = json.loads(output.read_text(encoding='utf-8'))
                    summaries[tag] = dict(
                        checkpoint_sha256=data['checkpoint_sha256'],
                        implementation=data['implementation'],
                        quadrature=data['quadrature'], summary=data['summary'],
                        groups={name: {key: value for key, value in group.items()
                                       if key.startswith('corrected_') and key in (
                                           'corrected_min', 'corrected_negative_count',
                                           'corrected_negative_fraction', 'corrected_negative_quantiles')}
                                for name, group in data['groups'].items()})
                (args.output / 'scheduler_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            print(tag, state[tag], flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in args.gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [key for key, value in state.items() if value.startswith('failed')]
    result = dict(run_count=len(state), failures=failures, runs=summaries,
                  scope='Full FP32 audits of final controlled checkpoints; no negative clipping or post-processing.')
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'Failed audits: {failures}')


if __name__ == '__main__':
    main()
