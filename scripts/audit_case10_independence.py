#!/usr/bin/env python3
"""Audit genuinely independent CASE10 fresh runs and their initialization pairs.

No checkpoint is modified. Missing/incomplete runs are reported and cause a
nonzero exit only with --require-complete. Final statistics must use the
fresh trajectories audited here, not the shared-parent continuation archive.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT.parent / 'CASE10'
SIX = CASE / 'results' / 'six_vacuum'
PHYSICS_KEYS = [
    'x_end', 'y_end', 'z_end', 'interfaces_x', 'interfaces_y', 'interfaces_z',
    'sigma_t', 'sigma_s', 'nu_sigma_f', 'mat_map', 'mat_names',
    'bc_left', 'bc_right', 'bc_bottom', 'bc_top', 'bc_front', 'bc_back',
    'bc_mode', 'vacuum_mode', 'sn_order', 'angle_method', 'fourier_dim',
    'n_hidden', 'n_layers', 'fourier_sigma', 'refine_mats', 'refine_n_hidden',
    'refine_n_layers', 'refine_fourier_dim',
]


def normalize(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    return value


def arguments(checkpoint):
    value = checkpoint['args']
    if isinstance(value, str):
        return json.loads(value)
    if hasattr(value, '__dict__'):
        return vars(value)
    return dict(value)


def state_sha256(checkpoint):
    digest = hashlib.sha256()
    for name, value in sorted(checkpoint['model_state_dict'].items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode('utf-8'))
        digest.update(str(array.shape).encode('ascii'))
        digest.update(array.tobytes())
    return digest.hexdigest()


def config_match(left, right):
    differences = {}
    for key in PHYSICS_KEYS:
        lv, rv = normalize(left.get(key, '<MISSING>')), normalize(right.get(key, '<MISSING>'))
        if lv != rv:
            differences[key] = {'actual': lv, 'expected': rv}
    return differences


def command_value(command, option):
    values = [command[index + 1] for index, token in enumerate(command[:-1]) if token == option]
    return values[0] if len(values) == 1 else None


def night_chain_checks(segments, segment_runs, run, run_dir, config_path,
                       expected_outer, expected_epochs, expected_init,
                       expected_offset, expected_arm, assignment):
    """Verify the complete night chain, including archived per-segment runs."""
    names = ('no_parent_checkpoint', 'fresh_config_recorded', 'outer_offset_protocol',
             'optimizer_state_protocol', 'budget', 'night_seed_and_arm_protocol',
             'night_window_and_gpu')
    checks = {name: False for name in names}
    if not segments or len(segment_runs) != len(segments) or any(item is None for item in segment_runs):
        return checks
    commands = [segment.get('command', []) for segment in segments]
    first_command = commands[0]
    remote_out = command_value(first_command, '--out')
    if not remote_out or Path(remote_out).name != run_dir.name:
        return checks
    # Night commands are recorded on Linux; do not let a Windows audit host
    # rewrite their checkpoint paths with backslashes.
    expected_latest = str(PurePosixPath(remote_out) / 'latest.pt')
    same_output = all(command_value(command, '--out') == remote_out for command in commands)
    first_fresh = (segments[0].get('fresh_start') is True and
                   segments[0].get('start_outer') == 0 and '--ckpt' not in first_command and
                   command_value(first_command, '--fresh-config') is not None and
                   Path(command_value(first_command, '--fresh-config')).name == config_path.name)
    own_resume = all(
        segment.get('fresh_start') is False and
        segment.get('resume_checkpoint') == expected_latest and
        command_value(segment.get('command', []), '--ckpt') == expected_latest and
        '--allow-existing-out' in segment.get('command', []) and
        '--fresh-config' not in segment.get('command', [])
        for segment in segments[1:])
    final_resume = (run.get('ckpt') is None if len(segments) == 1 else
                    run.get('ckpt') == expected_latest)
    checks['no_parent_checkpoint'] = (same_output and first_fresh and own_resume and final_resume and
                                      all(item.get('ckpt') is None for item in segment_runs[:1]) and
                                      all(item.get('ckpt') == expected_latest for item in segment_runs[1:]))
    checks['fresh_config_recorded'] = (
        first_fresh and bool(run.get('fresh_config') if len(segments) == 1 else True) and
        Path(segment_runs[0].get('fresh_config') or '').name == config_path.name)
    contiguous = all(segments[index].get('end_outer') == segments[index + 1].get('start_outer')
                     for index in range(len(segments) - 1))
    monotonic = all(isinstance(segment.get('start_outer'), int) and
                    isinstance(segment.get('end_outer'), int) and
                    0 <= segment['start_outer'] <= segment['end_outer'] <= expected_outer
                    for segment in segments)
    offsets = all(segment_runs[index].get('outer_offset') == segment.get('start_outer') and
                  (command_value(commands[index], '--outer-offset') == str(segment['start_outer'])
                   if index else '--outer-offset' not in commands[index])
                  for index, segment in enumerate(segments))
    checks['outer_offset_protocol'] = (segments[0].get('start_outer') == 0 and contiguous and
                                       monotonic and offsets and
                                       segments[-1].get('end_outer') == expected_outer and
                                       run.get('outer_offset') == segments[-1]['start_outer'])
    checks['optimizer_state_protocol'] = all(
        item.get('optimizer_state_restored') is (index > 0)
        for index, item in enumerate(segment_runs)) and run.get('optimizer_state_restored') is (len(segments) > 1)
    checks['budget'] = all(
        segment.get('planned_outer') == expected_outer and
        command_value(segment.get('command', []), '--epochs') == str(expected_epochs) and
        command_value(segment.get('command', []), '--outer') == str(expected_outer - segment['start_outer']) and
        item.get('epochs') == expected_epochs and item.get('outer') == expected_outer - segment['start_outer']
        for segment, item in zip(segments, segment_runs)) and (
            run.get('epochs') == expected_epochs and
            segments[-1]['start_outer'] + run.get('outer', -1) == expected_outer)
    checks['night_seed_and_arm_protocol'] = all(
        command_value(command, '--init-seed') == str(expected_init) and
        command_value(command, '--seed-offset') == str(expected_offset) and
        command_value(command, '--adaptive-domain') == expected_arm and
        item.get('init_seed') == expected_init and item.get('seed_offset') == expected_offset and
        item.get('adaptive_domain') == expected_arm and item.get('world_size') == 1
        for command, item in zip(commands, segment_runs))

    def valid_window(segment):
        try:
            started = datetime.fromisoformat(segment['start_local'])
            ended = datetime.fromisoformat(segment['end_local'])
            if started > ended:
                return False
            if segment.get('continuous_gpu0') is True:
                return (segment.get('cuda_visible_devices') == '0' and
                        segment.get('physical_gpu_uuid') == assignment.get('continuous_physical_gpu_uuid') and
                        segment.get('hard_deadline_termination') is False)
            window_start = datetime.fromisoformat(segment['window_start_local'])
            deadline = datetime.fromisoformat(segment['hard_deadline_local'])
            return (window_start.strftime('%H:%M') == '19:30' and
                    deadline.strftime('%H:%M') == '07:30' and
                    deadline - window_start == timedelta(hours=12) and
                    window_start <= started <= ended <= deadline + timedelta(seconds=75) and
                    segment.get('window_compliant') is True and
                    segment.get('cuda_visible_devices') == '1' and
                    segment.get('physical_gpu_uuid') == assignment.get('physical_gpu_uuid'))
        except (KeyError, TypeError, ValueError):
            return False

    checks['night_window_and_gpu'] = all(valid_window(segment) for segment in segments)
    return checks


def local_power_chain_checks(state, segment_runs, run, run_dir, config_path,
                             expected_outer, expected_epochs, expected_init,
                             expected_offset, expected_arm):
    """Verify one fresh local segment followed by its own power-loss resume."""
    checks = {name: False for name in
              ('no_parent_checkpoint', 'fresh_config_recorded', 'outer_offset_protocol',
               'optimizer_state_protocol', 'budget', 'local_power_seed_and_arm_protocol',
               'local_power_segments')}
    segments = state.get('segments', [])
    if len(segments) != 2 or len(segment_runs) != 2 or any(item is None for item in segment_runs):
        return checks
    first, second = segments
    first_run, final_run = segment_runs
    expected_latest = str(run_dir / 'latest.pt')
    commands = [first.get('command', []), second.get('command', [])]
    first_fresh = (first.get('fresh_start') is True and first.get('start_outer') == 0 and
                   first_run.get('ckpt') is None and '--ckpt' not in commands[0] and
                   Path(first_run.get('fresh_config') or '').name == config_path.name)
    own_resume = (second.get('fresh_start') is False and
                  second.get('resume_checkpoint') == expected_latest and
                  final_run.get('ckpt') == expected_latest and
                  command_value(commands[1], '--ckpt') == expected_latest and
                  '--allow-existing-out' in commands[1] and '--fresh-config' not in commands[1])
    checks['no_parent_checkpoint'] = first_fresh and own_resume
    checks['fresh_config_recorded'] = first_fresh and bool(first_run.get('fresh_config'))
    checks['outer_offset_protocol'] = (
        first.get('end_outer') == second.get('start_outer') and
        second.get('end_outer') == expected_outer and
        first_run.get('outer_offset') == 0 and
        final_run.get('outer_offset') == first.get('end_outer') and
        command_value(commands[1], '--outer-offset') == str(first.get('end_outer')))
    checks['optimizer_state_protocol'] = (
        first_run.get('optimizer_state_restored') is False and
        final_run.get('optimizer_state_restored') is True)
    checks['budget'] = (
        first_run.get('outer') == expected_outer and first_run.get('epochs') == expected_epochs and
        final_run.get('outer') == expected_outer - first.get('end_outer') and
        final_run.get('epochs') == expected_epochs and
        command_value(commands[0], '--outer') == str(expected_outer) and
        command_value(commands[1], '--outer') == str(expected_outer - first.get('end_outer')) and
        run == final_run)
    checks['local_power_seed_and_arm_protocol'] = all(
        item.get('init_seed') == expected_init and item.get('seed_offset') == expected_offset and
        item.get('adaptive_domain') == expected_arm and item.get('world_size') == 2
        for item in segment_runs)
    checks['local_power_segments'] = (
        first.get('power_interruption') is True and second.get('power_resume') is True and
        state.get('initial_segment_was_fresh_replacement') is True and
        state.get('parent_checkpoint_used_for_initialization') is False and
        state.get('power_resume_used_own_complete_checkpoint') is True and
        state.get('optimizer_state_restored_on_power_resume') is True and
        state.get('not_an_additional_random_seed') is True)
    return checks


def compare_fresh_parent(output: Path):
    """Record the large-case architecture/material equivalence explicitly."""
    parent_path = SIX / 'major_revision_20261004' / 'parent_outer_102.pt'
    fresh_path = SIX / 'large_prod_20260920' / 'fresh_config_large_6V.json'
    parent = arguments(torch.load(parent_path, map_location='cpu', weights_only=False))
    fresh = json.loads(fresh_path.read_text(encoding='utf-8'))
    differences = config_match(parent, fresh)
    result = {
        'status': 'pass' if not differences else 'fail',
        'compared_keys': PHYSICS_KEYS,
        'compared_key_count': len(PHYSICS_KEYS),
        'parent_checkpoint': str(parent_path),
        'fresh_config': str(fresh_path),
        'differences': differences,
        'note': 'The parent is used only as a configuration reference here; it is never a new-run initialization.',
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return not differences


def audit_family(family: str, require_complete: bool, output: Path):
    if family == 'small':
        expected_outer, expected_epochs, expected_world = 150, 50, 1
        expected_offsets = {s: 9000000 + (s - 1) * 1000 for s in (1, 2, 3)}
        arms = ('integral', 'differential')
        reference = json.loads((CASE / 'fresh_args_template.json').read_text(encoding='utf-8'))
        reference['vacuum_mode'] = 'exact_char'
    else:
        expected_outer, expected_epochs, expected_world = 200, 100, 2
        expected_offsets = {s: 9100000 + (s - 1) * 1000 for s in (1, 2, 3)}
        arms = ('global', 'rod')
        reference = json.loads((SIX / 'large_prod_20260920' /
                                'fresh_config_large_6V.json').read_text(encoding='utf-8'))
    execution_plan = None
    if family == 'large':
        plan_path = SIX / 'large_independent_20261214' / 'execution_plan.json'
        if plan_path.exists():
            execution_plan = json.loads(plan_path.read_text(encoding='utf-8'))
            if not execution_plan.get('scientific_protocol_unchanged'):
                raise ValueError('Execution plan does not certify an unchanged scientific protocol')

    records, failures = [], []
    for seed in (1, 2, 3):
        expected_init = 90214 + (seed - 1) * 1000
        for arm in arms:
            if family == 'small':
                run_dir = SIX / f'e2_true_s{seed}' / f'e2_objective_{arm}_s{seed}'
                config_path = run_dir.parent / f'fresh_args_template_e2_true_s{seed}.json'
            else:
                run_dir = SIX / 'large_independent_20261214' / f'large_s{seed}_{arm}'
                config_path = run_dir.parent / f'fresh_config_large_6V_s{seed}.json'
            job_id = f'large_s{seed}_{arm}'
            assignment = ((execution_plan or {}).get('assignments', {}).get(job_id, {})
                          if family == 'large' else {})
            run_world = int(assignment.get('world_size', expected_world))
            is_night = assignment.get('site') in ('l20_night', 'l20_hybrid')
            is_local_power = assignment.get('site') == 'local_power_recovery'
            record = {'seed_index': seed, 'arm': arm, 'run_dir': str(run_dir),
                      'expected_world_size': run_world, 'execution_assignment': assignment}
            records.append(record)
            initial_path = run_dir / 'initial_random.pt'
            final_path = run_dir / f'outer_{expected_outer:03d}.pt'
            run_path = run_dir / 'run.json'
            completion_path = run_dir / 'completion.json'
            provenance_path = run_dir / 'seed_provenance.json'
            night_path = run_dir / 'night_state.json'
            local_power_path = run_dir / 'local_power_recovery.json'
            required = [initial_path, final_path, run_path, completion_path, config_path]
            if family == 'large':
                required.append(provenance_path)
            if is_night:
                required.append(night_path)
            if is_local_power:
                required.append(local_power_path)
            missing = [p.name for p in required if not p.exists()]
            if missing:
                record['status'] = 'incomplete'
                record['missing'] = missing
                continue
            run = json.loads(run_path.read_text(encoding='utf-8'))
            completion = json.loads(completion_path.read_text(encoding='utf-8'))
            provenance = (json.loads(provenance_path.read_text(encoding='utf-8'))
                          if family == 'large' else {})
            night = json.loads(night_path.read_text(encoding='utf-8')) if is_night else None
            local_power = (json.loads(local_power_path.read_text(encoding='utf-8'))
                           if is_local_power else None)
            segments = (night.get('segments', []) if night else
                        local_power.get('segments', []) if local_power else [])
            segment_runs = []
            local_power_checks = {}
            if is_local_power:
                for index, segment in enumerate(segments):
                    segment_run_path = (run_path if index == len(segments) - 1 else
                                        run_dir / 'segments' /
                                        f'seg_upto_{segment.get("end_outer", -1):03d}' / 'run.json')
                    segment_runs.append(json.loads(segment_run_path.read_text(encoding='utf-8'))
                                        if segment_run_path.exists() else None)
                local_power_checks = local_power_chain_checks(
                    local_power, segment_runs, run, run_dir, config_path,
                    expected_outer, expected_epochs, expected_init, expected_offsets[seed], arm)
            if is_night:
                for index, segment in enumerate(segments):
                    segment_run_path = (run_path if index == len(segments) - 1 else
                                        run_dir / 'segments' /
                                        f'seg_upto_{segments[index + 1].get("start_outer", -1):03d}' / 'run.json')
                    segment_runs.append(json.loads(segment_run_path.read_text(encoding='utf-8'))
                                        if segment_run_path.exists() else None)
                night_checks = night_chain_checks(
                    segments, segment_runs, run, run_dir, config_path,
                    expected_outer, expected_epochs, expected_init, expected_offsets[seed],
                    arm, assignment)
            else:
                night_checks = {}
            initial = torch.load(initial_path, map_location='cpu', weights_only=False)
            final = torch.load(final_path, map_location='cpu', weights_only=False)
            initial_args, final_args = arguments(initial), arguments(final)
            config = json.loads(config_path.read_text(encoding='utf-8'))
            record.update({
                'status': 'present', 'initial_state_sha256': state_sha256(initial),
                'final_state_sha256': state_sha256(final),
                'initial_k_eff': float(initial['k_eff']),
                'final_k_eff': float(final['k_eff']),
                'final_outer': int(final['outer_iter']),
                'config_differences': config_match(initial_args, reference),
                'run_fresh_config_basename_matches': (night_checks['fresh_config_recorded']
                                                       if is_night else
                                                       local_power_checks['fresh_config_recorded']
                                                       if is_local_power else
                                                       Path(run.get('fresh_config') or '').name == config_path.name),
                'elapsed_training_seconds': completion.get('elapsed_training_seconds'),
                'night_segment_count': len(segments) if is_night else 0,
                'night_cumulative_active_wall_seconds': night.get('cumulative_active_wall_seconds') if night else None,
            })
            conditions = {
                'no_parent_checkpoint': (night_checks['no_parent_checkpoint'] if is_night else
                                          local_power_checks['no_parent_checkpoint'] if is_local_power else
                                          run.get('ckpt') is None),
                'fresh_config_recorded': (night_checks['fresh_config_recorded'] and
                                          night.get('init_seed') == expected_init and
                                          night.get('seed_offset') == expected_offsets[seed]
                                          if is_night else
                                          local_power_checks['fresh_config_recorded'] and
                                          local_power.get('init_seed') == expected_init and
                                          local_power.get('seed_offset') == expected_offsets[seed]
                                          if is_local_power else bool(run.get('fresh_config'))),
                'outer_offset_protocol': (night_checks['outer_offset_protocol'] if is_night else
                                           local_power_checks['outer_offset_protocol'] if is_local_power else
                                           run.get('outer_offset') == 0),
                'optimizer_state_protocol': (night_checks['optimizer_state_protocol'] if is_night else
                                              local_power_checks['optimizer_state_protocol'] if is_local_power else
                                              run.get('optimizer_state_restored') is False),
                'six_vacuum': run.get('six_vacuum') is True and
                              all(initial_args.get(f'bc_{f}') == 'V' for f in
                                  ('left', 'right', 'bottom', 'top', 'front', 'back')),
                'initialization_seed': run.get('init_seed') == expected_init,
                'sampling_seed': run.get('seed_offset') == expected_offsets[seed],
                'final_initialization_seed_recorded': final_args.get('initialization_provenance', {}).get('init_seed') == expected_init,
                'initial_k_one': float(initial['k_eff']) == 1.0,
                'initial_outer_zero': int(initial['outer_iter']) == 0,
                'initial_source_uniform': bool(np.all(np.asarray(initial['phi_old']) == 1)),
                'budget': (night_checks['budget'] if is_night else
                           local_power_checks['budget'] if is_local_power else
                           run.get('outer') == expected_outer and run.get('epochs') == expected_epochs),
                'world_size': run.get('world_size') == run_world,
                'recorded_execution_placement': (
                    family == 'small' or not assignment or
                    (assignment.get('site') == 'l20' and
                     provenance.get('execution_site') == 'l20' and
                     provenance.get('cuda_visible_devices') == '0' and
                     provenance.get('physical_gpu_uuid') == assignment.get('physical_gpu_uuid') and
                     run_world == 1) or
                    (is_night and night_checks['night_window_and_gpu'] and
                     night_checks['night_seed_and_arm_protocol'] and
                     provenance.get('segmented_same_trajectory') is True and run_world == 1 and
                     ((assignment.get('site') == 'l20_night' and
                       provenance.get('execution_site') == 'l20_night' and
                       provenance.get('cuda_visible_devices') == '1' and
                       provenance.get('physical_gpu_uuid') == assignment.get('physical_gpu_uuid')) or
                      (assignment.get('site') == 'l20_hybrid' and
                       provenance.get('execution_site') == 'l20_hybrid' and
                       provenance.get('night_cuda_visible_devices') == '1' and
                       provenance.get('night_physical_gpu_uuid') == assignment.get('physical_gpu_uuid') and
                       provenance.get('continuous_cuda_visible_devices') == '0' and
                       provenance.get('continuous_physical_gpu_uuid') == assignment.get('continuous_physical_gpu_uuid')))) or
                    (is_local_power and
                     local_power_checks['local_power_seed_and_arm_protocol'] and
                     local_power_checks['local_power_segments'] and
                     provenance.get('execution_site') == 'local_power_recovery' and
                     provenance.get('segmented_same_trajectory') is True and
                     provenance.get('power_resume') is True and run_world == 2) or
                    (assignment.get('site') == 'local')),
                'completed': completion.get('status') == 'completed' and
                             completion.get('completed_outer') == expected_outer and
                             completion.get('completed_updates') == expected_outer * expected_epochs,
                'final_checkpoint_outer': int(final['outer_iter']) == expected_outer,
                'weights_changed_by_training': record['initial_state_sha256'] != record['final_state_sha256'],
                'finite_final_k': math.isfinite(record['final_k_eff']),
                'physical_and_network_config_match': not record['config_differences'],
                'expected_arm': (run.get('transport_loss') == ('full_characteristic' if arm == 'integral' else 'pde')
                                 if family == 'small' else run.get('adaptive_domain') == arm),
            }
            record['checks'] = conditions
            failed = [name for name, passed in conditions.items() if not passed]
            if failed:
                record['status'] = 'fail'
                failures.append({'seed_index': seed, 'arm': arm, 'checks': failed})

    present = [r for r in records if 'initial_state_sha256' in r]
    pair_checks = []
    for seed in (1, 2, 3):
        pair = [r for r in present if r['seed_index'] == seed]
        passed = len(pair) == 2 and len({r['initial_state_sha256'] for r in pair}) == 1
        pair_checks.append({'seed_index': seed, 'same_initialization_within_pair': passed})
        if len(pair) == 2 and not passed:
            failures.append({'seed_index': seed, 'checks': ['paired_initialization_mismatch']})
    for seed in (1, 2, 3):
        own = {r['initial_state_sha256'] for r in present if r['seed_index'] == seed}
        other = {r['initial_state_sha256'] for r in present if r['seed_index'] != seed}
        if own & other:
            failures.append({'seed_index': seed, 'checks': ['cross_seed_initialization_collision']})
    final_hashes = [r['final_state_sha256'] for r in present]
    if len(final_hashes) != len(set(final_hashes)):
        failures.append({'checks': ['duplicate_final_weights']})
    completed = sum(r['status'] == 'present' for r in records)
    if require_complete and completed != 6:
        failures.append({'checks': [f'incomplete_matrix_{completed}_of_6']})
    result = {
        'status': 'pass' if not failures and completed == 6 else ('fail' if failures else 'incomplete'),
        'family': family, 'expected_runs': 6, 'verified_complete_runs': completed,
        'initialization_seeds': [90214, 91214, 92214],
        'sampling_seed_offsets': expected_offsets,
        'paired_initialization_checks': pair_checks,
        'all_final_weights_unique': len(final_hashes) == len(set(final_hashes)),
        'failures': failures, 'records': records,
        'execution_plan': execution_plan,
        'segmentation_note': 'Night-window segments resume the same trajectory and optimizer; they are not additional independent seeds.',
        'statistical_scope': 'Independent fresh initializations and sampling streams. Three seeds give descriptive variability, not a high-precision uncertainty estimate.',
        'excluded_from_independence_statistics': 'major_revision_20261004 large_s* trajectories share parent_outer_102.pt and are paired continuations only.',
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2, ensure_ascii=False), flush=True)
    return not failures and (completed == 6 or not require_complete)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', choices=['small', 'large', 'config'], required=True)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    default = ROOT / 'results' / 'analysis' / f'case10_{args.family}_independence_audit.json'
    output = args.output or default
    if args.family == 'config':
        passed = compare_fresh_parent(output)
    else:
        passed = audit_family(args.family, args.require_complete, output)
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
