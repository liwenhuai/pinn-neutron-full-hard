# Structurally hard-constrained PINNs for neutron transport

Code, data, figure assets, and provenance records accompanying the revised manuscript **“Structurally hard-constrained physics-informed neural networks for neutron transport: boundary enforcement, eigenvalue training, and cross-section inversion.”**

Public repository: <https://github.com/liwenhuai/pinn-neutron-full-hard>

## Scope

The repository covers steady, one-group, isotropic-scattering neutron-transport forward and inverse problems in Cartesian geometries. It includes shared-node interface constructions, vacuum and reflective boundary treatments, source iteration, controlled soft/hard comparisons, independent deterministic and Monte Carlo reference checks, and synthetic cross-section inversion experiments.

The manuscript contains nine cases, CASE1–CASE9. **The manuscript's CASE9 is stored under the internal archive name `case10`.** That internal name is retained so that paths, configuration hashes, source snapshots, and per-run provenance remain unchanged.

## Repository layout

| Path | Contents |
|---|---|
| `legacy/case1`–`legacy/case8` | Surviving training, reference, and plotting scripts for the original cases |
| `case6_inverse` | CASE6 network and inverse-problem implementations |
| `case7_training` | CASE7 network, training, and OpenMC scripts |
| `case10` | CASE9 configurations, source snapshots, references, run records, and feasible checkpoints |
| `scripts` | Controlled experiments, reference generation, audits, analysis, and figure regeneration |
| `data/supplementary` | Direction-, location-, seed-, configuration-, and trajectory-level CSV records |
| `results` | Analysis outputs and current figure assets |
| `provenance` | File hashes, run inventory, and records of excluded large files |
| `reference_update_20261226/case7_final` | Fresh CASE7 OpenMC reference, complete inputs, statepoint, uncertainties, and provenance |

## Environment

The current authors' local Python environment is recorded in `provenance/runtime_environment.json`; core package constraints are listed in `requirements.txt`. The principal environment is Python 3.12.16 with PyTorch 2.4.1+cu118. A CUDA-compatible PyTorch build is required for GPU training; CPU-only execution is generally limited to lightweight analysis and validation.

OpenMC is optional and is needed only to regenerate the CASE7 Monte Carlo reference, not to read the supplied NPZ output or run the deterministic/PINN analysis. The adopted CASE7 result was generated with OpenMC 0.15.0 using 1,000,000 particles per batch, 200 batches including 50 inactive batches, seed 20261226, and a `100^3` tally mesh. The generation script, XML inputs, MGXS library, gzip-repacked HDF5 statepoint, run log, voxel-wise tally standard deviations, and SHA-256 provenance are supplied. The compressed statepoint retains the numerical content of the original and is below GitHub's single-file size limit.

Install the Python dependencies in a new environment using the requirements file appropriate for the target CUDA platform. Do not overwrite an existing shared environment merely to match these versions.

## Integrity validation

From the repository root:

```bash
python scripts/validate_release.py --repository . --verify-checksums
```

This command performs static Python/JSON/CSV/NPZ checks, verifies copied-file and release SHA-256 records, checks the run inventory, and scans for private paths or credentials. It does not start training or a transport solver.

`provenance/checksums.sha256` covers the release files, excluding Git metadata. `provenance/copied_files.json` links public files to their source-relative provenance and hashes.

## Regenerating figures and tables

The response and manuscript analysis figures can be regenerated from the included CSV records:

```bash
python scripts/make_response_figures.py
python scripts/plot_revision_matrices.py
```

The scripts write into the repository's figure/output directories. They do not retrain a network.

Useful analysis and reference entry points include:

```text
scripts/run_case7_reference.py
scripts/sn3d_reference_solver.py
scripts/compare_case7_openmc.py
scripts/summarize_case7_reference.py
scripts/analyze_case7_runs.py
scripts/analyze_case6_inverse.py
scripts/run_case7_controlled.py
scripts/run_case7_fairness_extended.py
scripts/run_case7_optimization.py
scripts/run_case7_source_structure.py
scripts/run_case6_inverse_matrix.py
scripts/run_case6_inverse_extended.py
scripts/run_case6_model_discrepancy.py
```

Inspect each script's embedded protocol and the corresponding archived configuration before launching a calculation. The entry points document the implementation; they are not presented as a single one-click workflow for every historical trajectory.

## CASE1–CASE8 entry points

| Case | Principal surviving implementation | Additional revision workflow |
|---|---|---|
| CASE1 | `legacy/case1/train_unified_1d_v2.py` | `legacy/case1_sensitivity` |
| CASE2 | `legacy/case2/train_eigenvalue_1d.py` | `legacy/case2/sn32_eigenvalue_CASE2.py`, `openmc_case2.py` |
| CASE3 | `legacy/case3/train_node.py` | `legacy/case3/sn32_eigenvalue_CASE3.py`, `openmc_node.py` |
| CASE4 | `legacy/case4/train_4region_inverse.py` | `legacy/case4/plot_case4.py` |
| CASE5 | `legacy/case5/train_2d_4region.py` | `legacy/case5/SNreference.py` |
| CASE6 | `case6_inverse/inverse_2d_4region.py` | `scripts/run_case6_*.py`, `scripts/analyze_case6_inverse.py` |
| CASE7 | `case7_training/train_3d_8region.py` | `scripts/run_case7_*.py`, deterministic/OpenMC reference scripts |
| CASE8 | `legacy/case8/inverse_3d_8region.py` | `legacy/case8/inverse_3d_8region_ddp.py` |

Random seeds, completed run metadata, metrics, and checkpoint hashes are retained in the run records. Some original training scripts contain their configurations directly rather than using separate configuration files. Current reference results are linked to their actual generation inputs and post-processing scripts.

## CASE9 fresh-run staging

The CASE9 archive retains the internal `case10` directory name. To stage a fresh large-case run without starting training:

```bash
python scripts/stage_case10_public.py \
  --family large --seed 1 --arm global \
  --output runs/case9_seed1_global
```

For the small CASE9-related objective comparison:

```bash
python scripts/stage_case10_public.py \
  --family small --seed 1 --arm integral \
  --output runs/case9_small_seed1_integral
```

The staging script copies the relevant source snapshot, rewrites case/reference paths, and writes `reproduce_command.json`. It never starts training and never uses a historical checkpoint for fresh initialization. Review the generated command and hardware requirements before executing it.

## Large files and archival limitations

GitHub's single-file limit is enforced below 100 MB in this curated repository. Some large checkpoints and the finest CASE9 reference array are not included. The original uncompressed CASE7 statepoint is also excluded; the supplied gzip-repacked statepoint contains the same numerical data, and both original and compressed hashes are recorded in the CASE7 provenance JSON. The CASE9 exclusions are listed in:

```text
provenance/case10_excluded_large_files.json
```

Consequently, the GitHub package contains the full analysis records and feasible smaller checkpoints, but it is not a byte-for-byte copy of every large local checkpoint. The excluded local checkpoints are not required to read the included aggregate analyses or regenerate their figures and tables.

The reference-validation workflow is:

```bash
python scripts/prepare_case7_openmc_rerun.py
python scripts/compare_case7_openmc.py
python scripts/summarize_case7_reference.py
python scripts/analyze_case7_runs.py
python scripts/plot_revision_figures.py
```

The actual OpenMC generation command and all input files are retained under `reference_update_20261226/case7_final`. Physical peak GPU memory and energy use are not claimed where reliable measurements are unavailable.

## License

The repository is distributed under the MIT License; see `LICENSE`.
