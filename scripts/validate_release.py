#!/usr/bin/env python3
"""Validate the curated public release without running any simulations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

TEXT_SUFFIXES = {".py", ".json", ".csv", ".txt", ".md", ".yml", ".yaml", ".cff", ".gitignore"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--torch", action="store_true", help="Also CPU-load representative checkpoints")
    parser.add_argument("--verify-checksums", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repository.resolve()
    files = sorted(p for p in repo.rglob("*")
                   if p.is_file() and ".git" not in p.relative_to(repo).parts)
    checks = {}
    failures = []
    warnings = []

    oversized = [{"path": p.relative_to(repo).as_posix(), "bytes": p.stat().st_size}
                 for p in files if p.stat().st_size >= 100_000_000]
    checks["github_file_size"] = {"limit_exclusive_bytes": 100_000_000, "oversized": oversized}
    if oversized:
        failures.append("Files exceed the GitHub single-file limit")

    syntax_errors = []
    for path in files:
        if path.suffix.lower() == ".py":
            try:
                compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
            except Exception as exc:
                syntax_errors.append({"path": path.relative_to(repo).as_posix(), "error": str(exc)})
    checks["python_compile"] = {"files": sum(p.suffix.lower() == ".py" for p in files), "errors": syntax_errors}
    if syntax_errors:
        failures.append("Python syntax errors")

    json_errors = []
    for path in files:
        if path.suffix.lower() == ".json":
            try:
                json.loads(path.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                json_errors.append({"path": path.relative_to(repo).as_posix(), "error": str(exc)})
    checks["json_parse"] = {"files": sum(p.suffix.lower() == ".json" for p in files), "errors": json_errors}
    if json_errors:
        failures.append("JSON parse errors")

    csv_errors = []
    csv_rows = 0
    for path in files:
        if path.suffix.lower() == ".csv":
            try:
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.reader(stream))
                if not rows:
                    raise ValueError("empty CSV")
                csv_rows += len(rows) - 1
            except Exception as exc:
                csv_errors.append({"path": path.relative_to(repo).as_posix(), "error": str(exc)})
    checks["csv_parse"] = {"files": sum(p.suffix.lower() == ".csv" for p in files),
                           "data_rows": csv_rows, "errors": csv_errors}
    if csv_errors:
        failures.append("CSV parse errors")

    npz_errors = []
    npz_arrays = 0
    npz_files = [p for p in files if p.suffix.lower() == ".npz"]
    for path in npz_files:
        try:
            with np.load(path, allow_pickle=False) as archive:
                for name in archive.files:
                    value = archive[name]
                    if value.dtype.hasobject:
                        raise ValueError(f"object array requires pickle: {name}")
                    npz_arrays += 1
        except Exception as exc:
            npz_errors.append({"path": path.relative_to(repo).as_posix(), "error": str(exc)})
    checks["npz_read"] = {"files": len(npz_files), "arrays": npz_arrays,
                          "allow_pickle": False, "errors": npz_errors}
    if npz_errors:
        failures.append("NPZ read errors")

    copied_path = repo / "provenance" / "copied_files.json"
    copied = json.loads(copied_path.read_text(encoding="utf-8"))
    copied_index = {entry["path"]: entry for entry in copied["files"]}
    copy_errors = []
    for entry in copied["files"]:
        path = repo / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            copy_errors.append(entry["path"])
    checks["copied_file_integrity"] = {"files": len(copied["files"]), "errors": copy_errors}
    if copy_errors:
        failures.append("Copied-file hash/size mismatches")

    snapshot_errors = []
    snapshot_files = 0
    for info_path in repo.glob("case10/runs/*/*/source_snapshot.json"):
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for name, expected_public in info["public_sha256"].items():
            snapshot_files += 1
            public_path = repo / info["snapshot"] / name
            rel = public_path.relative_to(repo).as_posix()
            if not public_path.is_file() or sha256(public_path) != expected_public:
                snapshot_errors.append(f"public hash: {rel}")
            if rel not in copied_index or copied_index[rel]["source_sha256"] != info["source_hashes"][name]:
                snapshot_errors.append(f"source hash record: {rel}")
    checks["case10_source_snapshots"] = {"run_records": 16, "file_checks": snapshot_files,
                                        "errors": sorted(set(snapshot_errors))}
    if snapshot_errors:
        failures.append("CASE10 source snapshot mismatches")

    runs = json.loads((repo / "provenance" / "run_inventory.json").read_text(encoding="utf-8"))
    expected = {("original", "CASE1"): 36, ("original", "CASE2"): 36,
                ("original", "CASE3"): 14, ("original", "CASE4"): 8,
                ("original", "CASE5"): 9, ("original", "CASE6"): 6,
                ("original", "CASE7"): 10, ("original", "CASE8"): 6,
                ("case10_large", "CASE10"): 10, ("case10_small", "CASE10"): 6}
    inventory_errors = []
    for key, count in expected.items():
        actual = sum((row["cohort"], row["case"]) == key for row in runs)
        if actual != count:
            inventory_errors.append({"key": key, "expected": count, "actual": actual})
    case8_hard_char = sorted(row["seed"] for row in runs if row["case"] == "CASE8"
                             and row["cohort"] == "original" and row["family"] == "hard_char")
    if case8_hard_char != [300, 10001]:
        inventory_errors.append({"case8_hard_char_seeds": case8_hard_char, "expected": [300, 10001]})
    if sum(row["cohort"] == "revision" for row in runs) != 177:
        inventory_errors.append("Revision run count differs from 177")
    checks["run_inventory"] = {"runs": len(runs), "expected_groups": len(expected), "errors": inventory_errors}
    if inventory_errors:
        failures.append("Run inventory coverage errors")

    private_patterns = {
        "local_project_path": re.compile(r"(?i)(?:[DE]:[\\/]+FINAL-nodal|C:[\\/]+Users[\\/]+huai4)"),
        "remote_user_path": re.compile("/home/" + "P134458"),
        "private_key": re.compile(r"-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----"),
        "nonlocal_ipv4": re.compile(r"(?<![\d.])(?!(?:127\.0\.0\.1|0\.0\.0\.0)(?![\d.]))(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
    }
    privacy_findings = []
    for path in files:
        if path.name == ".env" or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
            privacy_findings.append({"path": path.relative_to(repo).as_posix(), "kind": "sensitive filename"})
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name != ".gitignore":
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        for kind, pattern in private_patterns.items():
            if pattern.search(text):
                privacy_findings.append({"path": path.relative_to(repo).as_posix(), "kind": kind})
    checks["privacy_scan"] = {"patterns": list(private_patterns), "findings": privacy_findings}
    if privacy_findings:
        failures.append("Private path/key/address findings require review")

    checkpoint_results = []
    if args.torch:
        import torch
        for path in sorted(p for p in files if p.suffix.lower() in {".pt", ".pth"}):
            try:
                value = torch.load(path, map_location="cpu", weights_only=False)
                checkpoint_results.append({"path": path.relative_to(repo).as_posix(), "loaded": True,
                                           "type": type(value).__name__,
                                           "keys": sorted(value.keys()) if isinstance(value, dict) else []})
            except Exception as exc:
                checkpoint_results.append({"path": path.relative_to(repo).as_posix(), "loaded": False,
                                           "error": str(exc)})
        if any(not row["loaded"] for row in checkpoint_results):
            failures.append("Checkpoint load errors")
        checks["checkpoint_cpu_load"] = {"torch_version": torch.__version__, "files": len(checkpoint_results),
                                        "results": checkpoint_results}
    else:
        checks["checkpoint_cpu_load"] = {"status": "not requested"}

    if args.verify_checksums:
        checksum_errors = []
        checksum_path = repo / "provenance" / "checksums.sha256"
        for line in checksum_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, rel = line.split("  ", 1)
            path = repo / rel
            if not path.is_file() or sha256(path) != expected:
                checksum_errors.append(rel)
        checks["release_checksums"] = {"errors": checksum_errors}
        if checksum_errors:
            failures.append("Release checksum errors")

    largest = max(files, key=lambda p: p.stat().st_size)
    report = {
        "status": "pass" if not failures else "fail",
        "repository_files_at_validation": len(files),
        "repository_bytes_at_validation": sum(p.stat().st_size for p in files),
        "largest_file": {"path": largest.relative_to(repo).as_posix(), "bytes": largest.stat().st_size},
        "failures": failures,
        "warnings": warnings + copied.get("warnings", []),
        "checks": checks,
        "scope_note": "Static/data integrity validation only; no training or solver was executed.",
    }
    print(json.dumps({k: report[k] for k in ["status", "repository_files_at_validation",
          "repository_bytes_at_validation", "largest_file", "failures", "warnings"]}, indent=2))
    if args.output:
        output = args.output if output_is_absolute(args.output) else repo / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report: {output}")
    if failures:
        sys.exit(1)


def output_is_absolute(path: Path) -> bool:
    return path.is_absolute()


if __name__ == "__main__":
    main()
