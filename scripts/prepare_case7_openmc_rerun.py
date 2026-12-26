#!/usr/bin/env python3
"""Validate and standardize the fresh, fully configured CASE7 OpenMC reference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reference_update_20261226" / "case7_final"
RAW = RUN / "case7_openmc_100cube_seed20261226.npz"
REFERENCE = RUN / "case7_openmc_reference.npz"
PROVENANCE = RUN / "case7_openmc_100cube_seed20261226.provenance.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    required_files = [
        "settings.xml", "geometry.xml", "materials.xml", "tallies.xml",
        "mgxs_multi.h5", "run.log",
    ]
    for name in required_files:
        if not (RUN / name).is_file():
            raise FileNotFoundError(RUN / name)
    original_statepoint = RUN / "statepoint.200.h5"
    compressed_statepoint = RUN / "statepoint.200.compressed.h5"
    if not original_statepoint.is_file() and not compressed_statepoint.is_file():
        raise FileNotFoundError("Neither the original nor compressed OpenMC statepoint is available")
    provenance = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    settings = provenance["settings"]
    expected = dict(particles=1_000_000, batches=200, inactive=50,
                    seed=20261226, run_mode="eigenvalue", energy_mode="multi-group")
    if settings != expected:
        raise ValueError(f"Unexpected OpenMC settings: {settings}")
    if provenance["openmc_version"] != "0.15.0" or provenance["mesh"] != [100, 100, 100]:
        raise ValueError("Unexpected OpenMC version or mesh")
    if sha256(RAW) != provenance["output_npz_sha256"]:
        raise ValueError("Raw NPZ digest does not match its provenance")
    if original_statepoint.is_file():
        if sha256(original_statepoint) != provenance["statepoint_sha256"]:
            raise ValueError("Original statepoint digest does not match its provenance")
        if compressed_statepoint.is_file():
            provenance["compressed_statepoint"] = {
                "file": compressed_statepoint.name,
                "source_file": original_statepoint.name,
                "source_sha256": provenance["statepoint_sha256"],
                "sha256": sha256(compressed_statepoint),
                "bytes": compressed_statepoint.stat().st_size,
                "transformation": "h5repack -f GZIP=4; numerical content unchanged",
            }
    else:
        compressed = provenance.get("compressed_statepoint")
        if not compressed or compressed["file"] != compressed_statepoint.name:
            raise ValueError("Compressed-statepoint provenance is missing")
        if sha256(compressed_statepoint) != compressed["sha256"]:
            raise ValueError("Compressed statepoint digest does not match its provenance")
        if compressed["source_sha256"] != provenance["statepoint_sha256"]:
            raise ValueError("Compressed statepoint is not linked to the recorded original")

    with np.load(RAW, allow_pickle=False) as data:
        required = {"x", "y", "z", "scalar_flux", "scalar_flux_std",
                    "scalar_flux_raw", "scalar_flux_raw_std", "keff", "keff_std"}
        missing = required - set(data.files)
        if missing:
            raise KeyError(f"Missing arrays: {sorted(missing)}")
        x, y, z = (np.asarray(data[key], dtype=np.float64) for key in ("x", "y", "z"))
        if (len(x), len(y), len(z)) != (100, 100, 100):
            raise ValueError("Expected a 100-cubed mesh")
        for coordinate in (x, y, z):
            np.testing.assert_allclose(coordinate, (np.arange(100) + 0.5) / 100,
                                       rtol=0.0, atol=1e-15)
        raw = np.asarray(data["scalar_flux_raw"], dtype=np.float64).reshape(-1)
        raw_std = np.asarray(data["scalar_flux_raw_std"], dtype=np.float64).reshape(-1)
        if raw.size != 1_000_000 or raw_std.size != raw.size:
            raise ValueError("Flux and uncertainty arrays must contain 100^3 entries")
        if not np.isfinite(raw).all() or np.any(raw <= 0):
            raise ValueError("Flux must be finite and strictly positive")
        if not np.isfinite(raw_std).all() or np.any(raw_std < 0):
            raise ValueError("Voxel-wise standard deviations must be finite and non-negative")
        # OpenMC mesh order is (z,y,x); all transport analyses use (x,y,z).
        phi = raw.reshape(100, 100, 100).transpose(2, 1, 0).copy()
        phi_std = raw_std.reshape(100, 100, 100).transpose(2, 1, 0).copy()
        normalization = float(phi.mean())
        phi /= normalization
        phi_std /= normalization
        k_eff = float(data["keff"])
        k_std = float(data["keff_std"])

    np.savez_compressed(
        REFERENCE, x=x, y=y, z=z, phi=phi, phi_std=phi_std,
        scalar_flux=phi, scalar_flux_std=phi_std,
        k_eff=np.float64(k_eff), keff=np.float64(k_eff), keff_std=np.float64(k_std),
        source_sha256=np.array(sha256(RAW)),
        orientation=np.array("phi and phi_std are stored as (x,y,z); source tally order was (z,y,x)"),
        normalization=np.array("Unit arithmetic mean over 100^3 voxels; standard deviations use the same normalization"),
        uncertainty=np.array("OpenMC tally standard deviations; no normalization-uncertainty propagation"),
    )
    provenance.pop("historical_result_used_in_manuscript", None)
    provenance["retained_files"] = required_files + [
        p.name for p in (original_statepoint, compressed_statepoint) if p.is_file()
    ]
    provenance.update({
        "purpose": "Fresh Monte Carlo reference adopted for the revised CASE7 analysis",
        "command": ("python case7_training/openmc_3d_with_provenance.py --nx 100 --ny 100 --nz 100 "
                    "--particles 1000000 --batches 200 --inactive 50 --seed 20261226 "
                    "--output case7_openmc_100cube_seed20261226.npz"),
        "standardized_reference": REFERENCE.name,
        "standardized_reference_sha256": sha256(REFERENCE),
        "retained_file_sha256": {
            name: sha256(RUN / name)
            for name in required_files + [p.name for p in (original_statepoint, compressed_statepoint) if p.is_file()]
        },
        "cross_section_provenance": "One-group isotropic MGXS library generated directly from the CASE7 macroscopic cross sections",
        "raw_mesh_tally_order": "(z,y,x)",
        "analysis_array_order": "(x,y,z)",
    })
    PROVENANCE.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({
        "reference": str(REFERENCE), "k_eff": k_eff, "k_eff_standard_error": k_std,
        "median_voxel_relative_standard_error": float(np.median(phi_std / phi)),
        "max_voxel_relative_standard_error": float(np.max(phi_std / phi)),
        "sha256": sha256(REFERENCE),
    }, indent=2))


if __name__ == "__main__":
    main()
