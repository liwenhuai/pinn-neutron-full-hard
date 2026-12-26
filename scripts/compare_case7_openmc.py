#!/usr/bin/env python3
"""Compare the converged deterministic CASE7 solution with independent OpenMC output."""
import ast
import hashlib
from pathlib import Path
import json

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from analyze_existing_case7 import region_map

ROOT = Path(__file__).resolve().parents[1]


def generator_provenance():
    path = ROOT / 'case7_training' / 'openmc_3d.py'
    source = path.read_text(encoding='utf-8')
    defaults = {}
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument'):
            continue
        try:
            flags = [ast.literal_eval(arg) for arg in node.args]
            default_node = next((kw.value for kw in node.keywords if kw.arg == 'default'), None)
            if default_node is not None:
                for flag in flags:
                    if isinstance(flag, str) and flag.startswith('--'):
                        defaults[flag[2:]] = ast.literal_eval(default_node)
        except (ValueError, TypeError):
            continue
    return dict(
        path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        script_defaults_not_verified_as_run_configuration=defaults,
        explicit_random_seed_in_script='settings.seed' in source,
        actual_configuration_evidence=('The archived NPZ verifies material data and a 100-cubed tally mesh, '
                                       'but contains no particles, batches, inactive batches, seed, or OpenMC version.'),
    )


def main():
    det_path = ROOT / 'results' / 'reference_conservative' / 'product_s32' / 'product_s32_mesh80.npz'
    mc_path = ROOT / 'reference_update_20261225' / 'openmc_case7_calc4_100cube.npz'
    with np.load(det_path) as det, np.load(mc_path) as mc:
        metadata = {key: dict(shape=list(mc[key].shape), dtype=str(mc[key].dtype)) for key in mc.files}
        x, y, z = (mc[key] for key in ('x', 'y', 'z'))
        mc_phi = mc['scalar_flux'] if 'scalar_flux' in mc else mc['phi']
        # The original OpenMC exporter stores 3-D flux as (z,y,x), as used by
        # the original plotting routine. Convert explicitly to (x,y,z).
        if mc_phi.ndim == 3:
            if mc_phi.shape != (len(z), len(y), len(x)):
                raise ValueError(f'Unexpected OpenMC shape {mc_phi.shape}')
            mc_phi_xyz = mc_phi.transpose(2, 1, 0)
        elif mc_phi.ndim == 1:
            mc_phi_xyz = mc_phi.reshape(len(z), len(y), len(x)).transpose(2, 1, 0)
        else:
            raise ValueError('OpenMC scalar flux must be 1-D or 3-D')
        rx, ry, rz = (det[key] for key in ('x', 'y', 'z'))
        interp = RegularGridInterpolator((x, y, z), mc_phi_xyz, bounds_error=True)
        RX, RY, RZ = np.meshgrid(rx, ry, rz, indexing='ij')
        mc_common = interp(np.column_stack((RX.ravel(), RY.ravel(), RZ.ravel()))).reshape(RX.shape)
        det_phi = det['phi'].astype(float)
        det_phi /= det_phi.mean()
        mc_common /= mc_common.mean()
        difference = det_phi - mc_common
        reg = (np.searchsorted([.5], rx, side='left')[:, None, None] * 4 +
               np.searchsorted([.5], ry, side='left')[None, :, None] * 2 +
               np.searchsorted([.5], rz, side='left')[None, None, :])
        regions = {}
        for r in range(8):
            mask = reg == r
            regions[str(r)] = float(np.linalg.norm(difference[mask]) / np.linalg.norm(mc_common[mask]))
        det_k = float(det['k_eff'])
        mc_k = float(mc['keff'] if 'keff' in mc else mc['k_eff'])
        mc_k_std = float(mc['keff_std']) if 'keff_std' in mc else None
        result = dict(
            deterministic_path=str(det_path), openmc_path=str(mc_path), openmc_metadata=metadata,
            openmc_generator=generator_provenance(),
            orientation='OpenMC (z,y,x) transposed to deterministic (x,y,z)',
            deterministic_k_eff=det_k, openmc_k_eff=mc_k, openmc_keff_std=mc_k_std,
            deterministic_minus_openmc_pcm=(det_k - mc_k) / mc_k * 1e5,
            deterministic_minus_openmc_in_openmc_std=(det_k - mc_k) / mc_k_std if mc_k_std and mc_k_std > 0 else None,
            normalized_flux_relative_l2=float(np.linalg.norm(difference) / np.linalg.norm(mc_common)),
            region_flux_relative_l2=regions,
            normalization='Each field has unit arithmetic mean on the common S32 cell-centered grid.',
            caveat='The archived NPZ provides a k-eff standard error but no voxel-wise flux standard errors; spatial flux differences therefore do not include Monte Carlo confidence intervals.')
    out = ROOT / 'results' / 'analysis' / 'case7_openmc_comparison.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'openmc_metadata'}, indent=2))


if __name__ == '__main__':
    main()
