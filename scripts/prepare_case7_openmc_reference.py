#!/usr/bin/env python3
"""Select and validate the distinct archived CASE7 OpenMC reference.

The original source archive is never modified. This script creates a raw copy,
a standardized cell-centered (x,y,z) reference for post-processing, and an
explicit audit separating observed arrays from unrecovered run metadata.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
SOURCE = PROJECT / 'CASE7-3D-forward' / '计算4' / 'openmc_3d_8region.npz'
SOURCE_SCRIPT = PROJECT / 'CASE7-3D-forward' / '计算4' / 'openmc_3d.py'
OUT = ROOT / 'reference_update_20261225'
RAW = OUT / 'openmc_case7_calc4_100cube.npz'
REFERENCE = OUT / 'case7_openmc_reference.npz'
DETERMINISTIC = (ROOT / 'results' / 'reference_conservative' / 'product_s32' /
                 'product_s32_mesh80.npz')
OLD_ADOPTED_SHA256 = '17c468a88f03581a5b154548b3be6e1b7ec155b73ace3f3bad49c0ce29bfa7c1'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def scalar(data, key):
    return float(np.asarray(data[key]).item())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not SOURCE.is_file() or not SOURCE_SCRIPT.is_file():
        raise FileNotFoundError('The selected CASE7 OpenMC archive or its surviving script is missing')
    source_hash = sha256(SOURCE)
    if source_hash == OLD_ADOPTED_SHA256:
        raise RuntimeError('The selected file is not distinct from the former adopted archive')

    # Copy first; all subsequent array operations use only the workspace copy.
    shutil.copy2(SOURCE, RAW)
    if sha256(RAW) != source_hash:
        raise RuntimeError('Raw reference copy failed its SHA-256 check')
    shutil.copy2(SOURCE_SCRIPT, OUT / 'openmc_3d_source.py')

    expected = {
        'x_end': 1.0, 'y_end': 1.0, 'z_end': 1.0,
        'sigma_t_fuel': 1.0, 'sigma_s_fuel': 0.7, 'nu_sigma_f_fuel': 0.8,
        'sigma_t_ref': 0.8, 'sigma_s_ref': 0.75,
    }
    with np.load(RAW, allow_pickle=False) as data:
        required = {'x', 'y', 'z', 'scalar_flux', 'scalar_flux_raw', 'keff', 'keff_std'}
        missing = required - set(data.files)
        if missing:
            raise KeyError(f'Missing reference arrays: {sorted(missing)}')
        for key, target in expected.items():
            if scalar(data, key) != target:
                raise ValueError(f'{key}={scalar(data, key)} does not match CASE7 value {target}')
        for key in ('interfaces_x', 'interfaces_y', 'interfaces_z'):
            if not np.array_equal(data[key], np.array([0.5])):
                raise ValueError(f'Unexpected material interface in {key}: {data[key]}')
        x, y, z = (np.asarray(data[key], dtype=np.float64) for key in ('x', 'y', 'z'))
        if (len(x), len(y), len(z)) != (100, 100, 100):
            raise ValueError(f'Expected a 100-cubed mesh, found {(len(x), len(y), len(z))}')
        for coord in (x, y, z):
            np.testing.assert_allclose(coord, (np.arange(100) + 0.5) / 100,
                                       rtol=0.0, atol=1e-15)
        raw_flat = np.asarray(data['scalar_flux_raw'], dtype=np.float64)
        normalized_flat = np.asarray(data['scalar_flux'], dtype=np.float64)
        if raw_flat.size != 1_000_000 or normalized_flat.size != 1_000_000:
            raise ValueError('The OpenMC flux arrays do not contain 100^3 values')
        if not np.isfinite(raw_flat).all() or np.any(raw_flat <= 0.0):
            raise ValueError('Reference flux must be finite and strictly positive')
        np.testing.assert_allclose(normalized_flat, raw_flat / raw_flat.mean(),
                                   rtol=2e-15, atol=2e-15)
        # Surviving exporter used OpenMC tally order (z,y,x). Store phi as
        # (x,y,z), matching the deterministic reference and transport_metrics.
        phi = raw_flat.reshape(len(z), len(y), len(x)).transpose(2, 1, 0).copy()
        phi /= phi.mean()
        k_eff = scalar(data, 'keff')
        k_std = scalar(data, 'keff_std')
        if not (np.isfinite(k_eff) and k_eff > 0 and np.isfinite(k_std) and k_std > 0):
            raise ValueError('Invalid OpenMC eigenvalue or standard error')
        npz_arrays = {key: {'shape': list(data[key].shape), 'dtype': str(data[key].dtype)}
                      for key in data.files}
        leakage = {key: scalar(data, key) for key in
                   ('leakage_xplus', 'leakage_yplus', 'leakage_zplus')}

    # Permutation differences quantify Monte Carlo spatial noise/imperfection;
    # they are diagnostics, not a symmetry-based correction of the reference.
    symmetry = {}
    for name, axes in {'swap_x_y': (1, 0, 2), 'swap_x_z': (2, 1, 0),
                       'reverse_all': (0, 1, 2)}.items():
        if name == 'reverse_all':
            # Reversing all axes maps the physical boundary conditions to a
            # different problem, so report only the permutation checks above.
            continue
        other = phi.transpose(axes)
        symmetry[name] = float(np.linalg.norm(phi - other) / np.linalg.norm(phi))

    with np.load(DETERMINISTIC, allow_pickle=False) as det:
        rx, ry, rz = (det[key] for key in ('x', 'y', 'z'))
        det_phi = np.asarray(det['phi'], dtype=np.float64)
        det_k = scalar(det, 'k_eff')
    interp = RegularGridInterpolator((x, y, z), phi, bounds_error=True)
    RX, RY, RZ = np.meshgrid(rx, ry, rz, indexing='ij')
    common = interp(np.column_stack((RX.ravel(), RY.ravel(), RZ.ravel()))).reshape(RX.shape)
    det_phi /= det_phi.mean()
    common /= common.mean()
    difference = det_phi - common
    reg = (np.searchsorted([.5], rx, side='left')[:, None, None] * 4 +
           np.searchsorted([.5], ry, side='left')[None, :, None] * 2 +
           np.searchsorted([.5], rz, side='left')[None, None, :])
    region_l2 = {str(r): float(np.linalg.norm(difference[reg == r]) /
                               np.linalg.norm(common[reg == r])) for r in range(8)}

    np.savez_compressed(
        REFERENCE,
        x=x, y=y, z=z, phi=phi, k_eff=np.float64(k_eff),
        keff=np.float64(k_eff), keff_std=np.float64(k_std),
        scalar_flux=phi, scalar_flux_raw=phi,
        source_sha256=np.array(source_hash),
        orientation=np.array('phi is stored as (x,y,z); source OpenMC flat tally was reshaped as (z,y,x) and transposed'),
        normalization=np.array('unit arithmetic mean over all 100^3 cell-centered voxels'),
    )
    if sha256(REFERENCE) == source_hash:
        raise RuntimeError('Standardized reference unexpectedly duplicates the raw source')

    audit = {
        'selection': {
            'source_relative': SOURCE.relative_to(PROJECT).as_posix(),
            'source_sha256': source_hash,
            'source_bytes': SOURCE.stat().st_size,
            'source_filesystem_modified_time': datetime.fromtimestamp(SOURCE.stat().st_mtime).isoformat(),
            'filesystem_time_is_not_verified_run_time': True,
            'raw_copy': RAW.name,
            'standardized_reference': REFERENCE.name,
            'standardized_reference_sha256': sha256(REFERENCE),
            'former_adopted_sha256': OLD_ADOPTED_SHA256,
            'distinct_from_former_adopted_archive': True,
            'selection_basis': ('Distinct surviving 100-cubed CASE7 OpenMC result in the calculation-4 directory; '
                                'all other surviving 100-cubed CASE7 copies except this file are byte-identical '
                                'to the formerly adopted archive.'),
            'new_openmc_run_performed': False,
        },
        'verified_from_npz': {
            'mesh': [100, 100, 100], 'k_eff': k_eff, 'k_eff_standard_error': k_std,
            'material_and_domain_scalars': expected,
            'interfaces': [0.5, 0.5, 0.5],
            'boundary_conditions_from_surviving_script': {
                'x_minus': 'reflective', 'x_plus': 'vacuum',
                'y_minus': 'reflective', 'y_plus': 'vacuum',
                'z_minus': 'reflective', 'z_plus': 'vacuum'},
            'flux_min': float(phi.min()), 'flux_max': float(phi.max()),
            'flux_mean': float(phi.mean()), 'all_flux_values_strictly_positive': True,
            'leakage_tallies_as_exported': leakage,
            'npz_arrays': npz_arrays,
        },
        'surviving_script': {
            'copy': 'openmc_3d_source.py', 'sha256': sha256(OUT / 'openmc_3d_source.py'),
            'matches_public_historical_generator': sha256(OUT / 'openmc_3d_source.py') == sha256(ROOT / 'case7_training' / 'openmc_3d.py'),
            'defaults_not_verified_as_actual_run_settings': {
                'particles': 100000, 'batches': 100, 'inactive': 20,
                'mesh': [20, 20, 20], 'explicit_seed': False},
        },
        'unrecovered_actual_run_metadata': [
            'particles', 'batches', 'inactive batches', 'random seed', 'OpenMC version',
            'voxel-wise tally standard deviations', 'statepoint', 'XML input set', 'run log'],
        'uncertainty_scope': ('The NPZ records the k-eff standard error only. No voxel-wise Monte Carlo '
                              'confidence interval can be assigned to flux errors.'),
        'orientation': 'Source flat OpenMC tally -> reshape (z,y,x) -> transpose to (x,y,z).',
        'normalization': 'Each compared flux field has unit arithmetic mean on the common comparison grid.',
        'deterministic_cross_check': {
            'path': str(DETERMINISTIC), 'deterministic_k_eff': det_k,
            'openmc_k_eff': k_eff, 'openmc_k_eff_standard_error': k_std,
            'deterministic_minus_openmc_pcm': (det_k - k_eff) / k_eff * 1e5,
            'deterministic_minus_openmc_in_openmc_standard_errors': (det_k - k_eff) / k_std,
            'normalized_flux_relative_l2': float(np.linalg.norm(difference) / np.linalg.norm(common)),
            'region_flux_relative_l2': region_l2,
            'common_grid': 'OpenMC 100^3 field interpolated to deterministic 80^3 cell centers',
        },
        'monte_carlo_axis_permutation_diagnostics_not_corrected': symmetry,
        'case8_modified': False,
        'case10_modified': False,
        'pinn_training_rerun': False,
    }
    (OUT / 'selection_audit.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({
        'reference': str(REFERENCE), 'sha256': sha256(REFERENCE),
        'k_eff': k_eff, 'k_std': k_std,
        'deterministic_minus_openmc_pcm': audit['deterministic_cross_check']['deterministic_minus_openmc_pcm'],
        'flux_relative_l2': audit['deterministic_cross_check']['normalized_flux_relative_l2'],
        'axis_permutation_diagnostics': symmetry,
    }, indent=2))


if __name__ == '__main__':
    main()
