#!/usr/bin/env python3
"""Stage a runnable CASE10 directory from the curated public release.

This helper copies source files and rewrites input/reference paths. It never
starts training and never uses a historical checkpoint for initialization.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import shutil
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["large", "small"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    if args.family == "large":
        if args.seed not in [1, 2, 3, 4, 5] or args.arm not in ["global", "rod"]:
            parser.error("Large runs use seeds 1-5 and arms global/rod.")
        cohort = ("large_independent_20261214" if args.seed <= 3
                  else "large_independent_extension_20261219")
        run_name = f"large_s{args.seed}_{args.arm}"
        config_pattern = f"fresh_config_large_6V_s{args.seed}.json"
        case_name = "case_15x15x16_6V.npz"
        reference_name = "reference_6V_s4_60x60x64.npz"
    else:
        if args.seed not in [1, 2, 3] or args.arm not in ["integral", "differential"]:
            parser.error("Small runs use seeds 1-3 and arms integral/differential.")
        cohort = f"e2_true_s{args.seed}"
        run_name = f"e2_objective_{args.arm}_s{args.seed}"
        config_pattern = f"fresh_args_template_e2_true_s{args.seed}.json"
        case_name = "case_5x5x6_rodt050_6V.npz"
        reference_name = "reference_s4_40x40x48.npz"

    run_dir = repo / "case10" / "runs" / cohort / run_name
    snapshot_info = json.loads((run_dir / "source_snapshot.json").read_text(encoding="utf-8"))
    snapshot = repo / snapshot_info["snapshot"]
    config_candidates = list((repo / "case10" / "configs" / cohort).glob(config_pattern))
    if len(config_candidates) != 1:
        raise FileNotFoundError(f"Expected one public fresh configuration matching {config_pattern}")
    config = json.loads(config_candidates[0].read_text(encoding="utf-8"))
    config["case_npz"] = str((repo / "case10" / "references" / case_name).resolve())
    config["ref_path"] = str((repo / "case10" / "references" / reference_name).resolve())

    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    for source_dir in [snapshot, repo / "case10" / "runtime"]:
        for src in sorted(source_dir.glob("*.py")):
            shutil.copy2(src, out / src.name)
    fresh_config = out / "fresh_config.json"
    fresh_config.write_text(json.dumps(config, indent=2), encoding="utf-8")

    provenance = json.loads((run_dir / "seed_provenance.json").read_text(encoding="utf-8"))
    original_command = provenance.get("command") or provenance.get("cmd")
    if original_command is None:
        raise ValueError("Seed provenance contains no archived command")
    script_index = next(i for i, token in enumerate(original_command)
                        if token.replace("\\", "/").endswith("run_recovery.py"))
    prefix = original_command[:script_index]
    distributed = len(prefix) >= 3 and prefix[1:3] == ["-m", "torch.distributed.run"]
    command = [sys.executable] + (prefix[1:] if distributed else []) + [str(out / "run_recovery.py")]
    run_args = list(original_command[script_index + 1:])
    for option, value in [("--out", str(out)), ("--fresh-config", str(fresh_config))]:
        if option not in run_args:
            raise ValueError(f"Archived command lacks required option {option}")
        run_args[run_args.index(option) + 1] = value
    if "--stop-file" in run_args:
        index = run_args.index("--stop-file")
        del run_args[index:index + 2]
    command.extend(run_args)
    (out / "reproduce_command.json").write_text(json.dumps({
        "command": command,
        "fresh_initialization": True,
        "seed": args.seed,
        "arm": args.arm,
        "family": args.family,
        "note": "Paths are staged for this public release. The command was generated, not executed."
    }, indent=2), encoding="utf-8")
    print(f"Staged {args.family} CASE10 seed {args.seed}, arm {args.arm}, in {out}")
    print("Training was NOT started. Review and run:")
    print(shlex.join(command))


if __name__ == "__main__":
    main()
