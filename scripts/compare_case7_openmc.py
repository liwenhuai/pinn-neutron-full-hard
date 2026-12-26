#!/usr/bin/env python3
"""Compare the converged deterministic CASE7 solution with the fresh OpenMC run."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    det_path = ROOT / "results" / "reference_conservative" / "product_s32" / "product_s32_mesh80.npz"
    run = ROOT / "reference_update_20261226" / "case7_final"
    mc_path = run / "case7_openmc_reference.npz"
    provenance_path = run / "case7_openmc_100cube_seed20261226.provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if sha256(mc_path) != provenance["standardized_reference_sha256"]:
        raise ValueError("Standardized reference digest mismatch")
    with np.load(det_path) as det, np.load(mc_path) as mc:
        x, y, z = (mc[key] for key in ("x", "y", "z"))
        mc_phi = np.asarray(mc["phi"], dtype=np.float64)
        mc_std = np.asarray(mc["phi_std"], dtype=np.float64)
        if mc_phi.shape != (100, 100, 100) or mc_std.shape != mc_phi.shape:
            raise ValueError("Expected standardized 100-cubed flux and uncertainty arrays")
        rx, ry, rz = (det[key] for key in ("x", "y", "z"))
        interp = RegularGridInterpolator((x, y, z), mc_phi, bounds_error=True)
        interp_std = RegularGridInterpolator((x, y, z), mc_std, bounds_error=True)
        RX, RY, RZ = np.meshgrid(rx, ry, rz, indexing="ij")
        points = np.column_stack((RX.ravel(), RY.ravel(), RZ.ravel()))
        mc_common = interp(points).reshape(RX.shape)
        mc_std_common = interp_std(points).reshape(RX.shape)
        det_phi = det["phi"].astype(float)
        det_phi /= det_phi.mean()
        mc_common /= mc_common.mean()
        mc_std_common /= mc_common.mean()
        difference = det_phi - mc_common
        reg = (np.searchsorted([.5], rx, side="left")[:, None, None] * 4 +
               np.searchsorted([.5], ry, side="left")[None, :, None] * 2 +
               np.searchsorted([.5], rz, side="left")[None, None, :])
        regions = {}
        for r in range(8):
            mask = reg == r
            regions[str(r)] = float(np.linalg.norm(difference[mask]) / np.linalg.norm(mc_common[mask]))
        det_k = float(det["k_eff"])
        mc_k = float(mc["keff"])
        mc_k_std = float(mc["keff_std"])
        result = dict(
            deterministic_path=str(det_path), openmc_path=str(mc_path),
            openmc_sha256=sha256(mc_path), openmc_provenance=provenance,
            orientation="OpenMC tally converted from (z,y,x) to standardized (x,y,z)",
            deterministic_k_eff=det_k, openmc_k_eff=mc_k, openmc_keff_std=mc_k_std,
            deterministic_minus_openmc_pcm=(det_k - mc_k) / mc_k * 1e5,
            deterministic_minus_openmc_in_openmc_std=(det_k - mc_k) / mc_k_std,
            normalized_flux_relative_l2=float(np.linalg.norm(difference) / np.linalg.norm(mc_common)),
            region_flux_relative_l2=regions,
            normalization="Each field has unit arithmetic mean on the common S32 cell-centered grid.",
            interpolated_voxel_standard_error=dict(
                median=float(np.median(mc_std_common)), maximum=float(np.max(mc_std_common)),
                median_relative=float(np.median(mc_std_common / mc_common)),
                maximum_relative=float(np.max(mc_std_common / mc_common))),
            uncertainty_note=("OpenMC voxel-wise tally standard deviations are retained and interpolated for diagnostics. "
                              "No spatial covariance or normalization-uncertainty propagation is assumed."),
        )
    out = ROOT / "results" / "analysis" / "case7_openmc_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {key: value for key, value in result.items() if key != "openmc_provenance"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
