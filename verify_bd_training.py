"""Verify the paired training-seed-43 B/D controls before evaluation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    root = args.experiment
    manifest_path = root / "formal/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"]["train"]
    order = np.random.default_rng(43).permutation(len(samples))
    expected = [(samples[index]["episode"], samples[index]["frame"]) for index in order]
    previous_order = np.random.default_rng(42).permutation(len(samples))
    reports = {}
    for group in ("B", "D"):
        report = json.loads((root / f"training-{group}/verification.json").read_text())
        assert (report["group"], report["seed"], report["steps"]) == (group, 43, 1000)
        assert report["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        assert report["training_order_sha256"] == hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
        rows = [json.loads(line) for line in (root / f"logs/train-{group}.log").read_text().splitlines()
                if line.startswith("{")]
        steps = [row for row in rows if "step" in row]
        assert [row["step"] for row in steps] == list(range(1, 1001))
        assert [(row["episode"], row["frame"]) for row in steps] == expected
        assert all(math.isfinite(row[name]) for row in steps
                   for name in ("loss", "action", "alignment", "adapter_gradient", "adapter_update"))
        assert all(row["adapter_update"] > 0 for row in steps)
        if group == "D":
            assert report["teacher_position_sha256"] == hashlib.sha256((root / "position.npy").read_bytes()).hexdigest()
            assert any(row.get("alignment_only_adapter_gradient", 0) > 0 for row in rows)
        reports[group] = report
    assert reports["B"]["initial_adapter_sha256"] == reports["D"]["initial_adapter_sha256"]
    assert sum(order != previous_order) > 900
    output = {
        "status": "passed", "training_seed": 43, "paired_steps": 1000,
        "identical_initial_adapters": True, "identical_sample_order": True,
        "sample_positions_different_from_seed42": int(sum(order != previous_order)),
        "initial_adapter_sha256": reports["B"]["initial_adapter_sha256"],
        "reports": reports,
    }
    (root / "paired-training-verification.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "reports"}), flush=True)


if __name__ == "__main__":
    main()
