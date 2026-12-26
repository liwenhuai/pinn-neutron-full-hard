#!/usr/bin/env python3
"""FP32 audit of the actual CASE7 hard-constrained checkpoints.

No clipping or post-processing is applied. The script reports the implemented
sigmoid correction as-is, including all discrete directions and additional
near-grazing directions, and evaluates both the free and fully corrected fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CASE7 = ROOT / "CASE7-3D-forward" / "计算3"
sys.path.insert(0, str(CASE7))
from net3d_8region import HardInterfaceNet3D  # noqa: E402
from train_3d_8region import generate_level_symmetric_3d_np  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stats(values: np.ndarray, points: np.ndarray, directions: np.ndarray,
          prefix: str = "") -> dict:
    flat = values.reshape(-1)
    neg = flat < 0.0
    min_idx = int(np.argmin(flat))
    point_idx, dir_idx = np.unravel_index(min_idx, values.shape)
    out = {
        prefix + "count": int(flat.size),
        prefix + "min": float(flat.min()),
        prefix + "max": float(flat.max()),
        prefix + "mean": float(flat.mean()),
        prefix + "negative_count": int(neg.sum()),
        prefix + "negative_fraction": float(neg.mean()),
        prefix + "negative_count_below_minus_1e-8": int((flat < -1e-8).sum()),
        prefix + "negative_count_below_minus_1e-6": int((flat < -1e-6).sum()),
        prefix + "min_point_xyz": points[point_idx].tolist(),
        prefix + "min_direction": directions[dir_idx].tolist(),
    }
    if neg.any():
        out[prefix + "negative_quantiles"] = {
            str(q): float(np.quantile(flat[neg], q)) for q in (0.0, 0.01, 0.1, 0.5, 0.9, 1.0)
        }
    return out


def evaluate(model, points_np, directions_np, device, chunk_points=64,
             include_free=True):
    directions = torch.as_tensor(directions_np, dtype=torch.float32, device=device)
    mx = directions[:, 0]
    my = directions[:, 1]
    mz = directions[:, 2]
    n_dir = len(directions)
    corrected_parts, free_parts = [], []
    with torch.no_grad():
        for start in range(0, len(points_np), chunk_points):
            p = torch.as_tensor(points_np[start:start + chunk_points],
                                dtype=torch.float32, device=device)
            n = len(p)
            args = (p[:, 0].repeat_interleave(n_dir),
                    p[:, 1].repeat_interleave(n_dir),
                    p[:, 2].repeat_interleave(n_dir),
                    mx.repeat(n), my.repeat(n), mz.repeat(n))
            psi = model(*args).reshape(n, n_dir).float().cpu().numpy()
            corrected_parts.append(psi)
            if include_free:
                free = model._forward_node_interp(*args).reshape(n, n_dir).float().cpu().numpy()
                free_parts.append(free)
    corrected = np.concatenate(corrected_parts, axis=0)
    free = np.concatenate(free_parts, axis=0) if include_free else None
    return corrected, free


def make_groups(args, n_uniform, n_special, seed=20261214):
    rng = np.random.default_rng(seed)
    delta = float(args["delta"])
    groups = {"uniform": rng.random((n_uniform, 3))}

    for face, axis, value, sign in (
        ("right", 0, 1.0, 1.0), ("top", 1, 1.0, 1.0), ("back", 2, 1.0, 1.0),
        ("left_reflective", 0, 0.0, -1.0),
        ("bottom_reflective", 1, 0.0, -1.0),
        ("front_reflective", 2, 0.0, -1.0),
    ):
        for label, scale in (("layer", delta), ("near", 2 * delta)):
            p = rng.random((n_special, 3))
            # Logarithmic distances resolve the boundary and the layer interior.
            d = 10 ** rng.uniform(-8, math.log10(scale), n_special)
            p[:, axis] = value - sign * d
            groups[f"{face}_{label}"] = p

    # Material interfaces, excluding exact nodal points by a tiny random offset.
    for axis, name in enumerate("xyz"):
        p = rng.random((n_special, 3))
        p[:, axis] = 0.5 + rng.choice([-1.0, 1.0], n_special) * 1e-6
        groups[f"interface_{name}"] = p

    # Vacuum-vacuum edges and the all-vacuum corner.
    for axes, name in (((0, 1), "edge_right_top"),
                       ((0, 2), "edge_right_back"),
                       ((1, 2), "edge_top_back")):
        p = rng.random((n_special, 3))
        for axis in axes:
            p[:, axis] = 1.0 - 10 ** rng.uniform(-8, math.log10(2 * delta), n_special)
        groups[name] = p
    p = rng.random((n_special, 3))
    for axis in range(3):
        p[:, axis] = 1.0 - 10 ** rng.uniform(-8, math.log10(2 * delta), n_special)
    groups["corner_right_top_back"] = p
    return groups


def grazing_directions(base_dirs, axis, incoming_sign):
    """Directions with normal component approaching zero from incoming side."""
    selected = []
    # Three distinct tangent orientations, including the most grazing quadrature one.
    order = np.argsort(np.abs(base_dirs[:, axis]))
    base_indices = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
    for idx in base_indices:
        base = base_dirs[idx]
        tangent = np.delete(base, axis)
        tangent_norm = np.linalg.norm(tangent)
        if tangent_norm < 1e-12:
            continue
        tangent /= tangent_norm
        for normal_abs in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2666354015167047):
            d = np.zeros(3)
            d[axis] = incoming_sign * normal_abs
            other = [i for i in range(3) if i != axis]
            d[other] = tangent * math.sqrt(max(0.0, 1.0 - normal_abs ** 2))
            selected.append(d)
    return np.asarray(selected)


def profile_inference(model, directions_np, device, n_points=256, repeats=5):
    p = torch.rand((n_points, 3), device=device)
    d = torch.as_tensor(directions_np, dtype=torch.float32, device=device)
    m = len(d)
    args = (p[:, 0].repeat_interleave(m), p[:, 1].repeat_interleave(m),
            p[:, 2].repeat_interleave(m), d[:, 0].repeat(n_points),
            d[:, 1].repeat(n_points), d[:, 2].repeat(n_points))
    with torch.no_grad():
        model(*args)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(*args)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
    return {
        "points": n_points,
        "directions": m,
        "angular_evaluations_per_call": n_points * m,
        "mean_ms": elapsed / repeats * 1000,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2 ** 20,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n-uniform", type=int, default=2048)
    ap.add_argument("--n-special", type=int, default=512)
    args_cli = ap.parse_args()

    ckpt_path = args_cli.checkpoint.resolve()
    output = args_cli.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args_cli.gpu}")
    torch.cuda.set_device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    a = ckpt["args"]
    model = HardInterfaceNet3D(
        x_end=a["x_end"], y_end=a["y_end"], z_end=a["z_end"],
        interfaces_x=a["interfaces_x"], interfaces_y=a["interfaces_y"],
        interfaces_z=a["interfaces_z"], bc_left=a["bc_left"], bc_right=a["bc_right"],
        bc_bottom=a["bc_bottom"], bc_top=a["bc_top"], bc_front=a["bc_front"],
        bc_back=a["bc_back"], sigma_t=a["sigma_t"], sigma_s=a["sigma_s"],
        nu_sigma_f=a["nu_sigma_f"], delta=a["delta"], fourier_dim=a["fourier_dim"],
        n_hidden=a["n_hidden"], n_layers=a["n_layers"], sigma=a["fourier_sigma"],
        vacuum_mode=a["vacuum_mode"], use_checkpoint=False,
    ).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    dirs_np = np.stack(generate_level_symmetric_3d_np(a["sn_order"])[:3], axis=1)
    weights = generate_level_symmetric_3d_np(a["sn_order"])[3]
    result = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256(ckpt_path),
        "args": a,
        "implementation": {"incoming_indicator": "sigmoid(-Omega.n/epsilon)",
                           "epsilon": 0.001, "evaluation_precision": "fp32",
                           "negative_clipping_in_this_audit": False},
        "checkpoint_k_eff": float(ckpt["k_eff"]),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "trainable_parameter_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "quadrature": {
            "order": int(a["sn_order"]), "direction_count": len(dirs_np),
            "weight_sum": float(weights.sum()),
            "min_abs_direction_component": float(np.abs(dirs_np).min()),
        },
        "inference_profile": profile_inference(model, dirs_np, device),
        "groups": {}, "boundary_by_direction": {}, "near_grazing": {},
    }

    groups = make_groups(a, args_cli.n_uniform, args_cli.n_special)
    for name, points in groups.items():
        t0 = time.perf_counter()
        psi, free = evaluate(model, points, dirs_np, device)
        group = stats(psi, points, dirs_np, "corrected_")
        group.update(stats(free, points, dirs_np, "free_"))
        group["elapsed_seconds"] = time.perf_counter() - t0
        result["groups"][name] = group
        print(name, "min", group["corrected_min"], "negative_fraction",
              group["corrected_negative_fraction"], flush=True)

    n_boundary = 256
    rng = np.random.default_rng(20261215)
    for face, axis, value, incoming_sign in (
        ("right", 0, 1.0, -1.0), ("top", 1, 1.0, -1.0), ("back", 2, 1.0, -1.0)):
        points = rng.random((n_boundary, 3))
        points[:, axis] = value
        incoming = dirs_np[:, axis] * incoming_sign > 0
        in_dirs = dirs_np[incoming]
        psi, free = evaluate(model, points, in_dirs, device)
        for j, direction in enumerate(in_dirs):
            result["boundary_by_direction"][f"{face}/dir_{j:02d}"] = {
                "direction": direction.tolist(),
                "normal_component": float(direction[axis]),
                "max_abs_corrected": float(np.abs(psi[:, j]).max()),
                "rms_corrected": float(np.sqrt(np.mean(psi[:, j] ** 2))),
                "max_relative_to_free": float(np.max(np.abs(psi[:, j]) / np.maximum(free[:, j], 1e-30))),
                "mean_corrected": float(psi[:, j].mean()),
            }
        gd = grazing_directions(dirs_np, axis, incoming_sign)
        gps_i, gfree = evaluate(model, points, gd, device)
        result["near_grazing"][face] = []
        for j, direction in enumerate(gd):
            result["near_grazing"][face].append({
                "direction": direction.tolist(),
                "normal_component": float(direction[axis]),
                "max_abs_corrected": float(np.abs(gps_i[:, j]).max()),
                "max_relative_to_free": float(np.max(np.abs(gps_i[:, j]) / np.maximum(gfree[:, j], 1e-30))),
            })
        print(face, "boundary max", max(v["max_abs_corrected"] for k, v in result["boundary_by_direction"].items() if k.startswith(face + "/")),
              "grazing max", max(v["max_abs_corrected"] for v in result["near_grazing"][face]), flush=True)

    result["summary"] = {
        "global_corrected_min": min(g["corrected_min"] for g in result["groups"].values()),
        "any_negative_corrected": any(g["corrected_negative_count"] > 0 for g in result["groups"].values()),
        "any_negative_free": any(g["free_negative_count"] > 0 for g in result["groups"].values()),
        "max_discrete_boundary_abs": max(v["max_abs_corrected"] for v in result["boundary_by_direction"].values()),
        "max_grazing_boundary_abs": max(v["max_abs_corrected"] for face in result["near_grazing"].values() for v in face),
    }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2), flush=True)
    print("Wrote", output, flush=True)


if __name__ == "__main__":
    main()
