"""Prepare and verify Spatial Forcing's additive teacher position embedding."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

from vggt.heads.utils import create_uv_grid, position_grid_to_embed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("Teacher position embedding already exists")
    grid = create_uv_grid(37, 37, aspect_ratio=1.0, dtype=torch.float32, device="cpu")
    embedding = position_grid_to_embed(grid, 2048) * 0.1
    spatial = embedding.permute(2, 0, 1)[None]
    pooled = functional.interpolate(spatial, size=(16, 16), mode="bilinear", align_corners=True)
    target = pooled.permute(0, 2, 3, 1).reshape(1, 1, 256, 2048).expand(1, 2, -1, -1).numpy().copy()

    spec = importlib.util.spec_from_file_location("sf_pooling_reference", args.reference)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = module._apply_pos_embed(torch.zeros(2, 2048, 37, 37), 518, 518)
    expected = functional.interpolate(expected, size=(16, 16), mode="bilinear", align_corners=True)
    expected = expected.permute(0, 2, 3, 1).reshape(1, 2, 256, 2048).numpy()
    np.testing.assert_array_equal(target, expected)
    assert target.dtype == np.float32 and np.isfinite(target).all()
    assert np.max(np.abs(target[:, :, 0] - target[:, :, -1])) > 0.01

    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sample = manifest["samples"]["train"][0]
    cached = np.load(args.dataset / "teacher" / sample["teacher"], allow_pickle=False).astype(np.float32)[None]
    actual_delta = (cached + target) - cached
    roundoff_bound = np.finfo(np.float32).eps * (np.abs(cached) + 2 * np.abs(target))
    if not np.all(np.abs(actual_delta - target) <= roundoff_bound):
        raise ValueError("Teacher target difference exceeds the FP32 arithmetic bound")
    with args.output.with_suffix(".part").open("wb") as stream:
        np.save(stream, target, allow_pickle=False)
    args.output.with_suffix(".part").replace(args.output)
    report = {
        "status": "passed", "source": "Spatial-Forcing-bbb1653",
        "reference_file": str(args.reference),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "dataset_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "position_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "shape": list(target.shape), "dtype": str(target.dtype),
        "ratio": 0.1, "omega_0": 100, "source_grid": [37, 37], "target_grid": [16, 16],
        "formula": "cached_teacher.float32 + bilinear(0.1 * upstream_uv_sincos, align_corners=True)",
        "upstream_position_max_abs_difference": float(np.max(np.abs(target - expected))),
        "observed_addition_max_abs_error": float(np.max(np.abs(actual_delta - target))),
        "relative_position_norm": float(np.linalg.norm(target) / np.linalg.norm(cached)),
    }
    args.output.with_suffix(".verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
