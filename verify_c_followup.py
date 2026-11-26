"""Verify the C43 follow-up against its preserved B43 and D43 controls."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def steps(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    updates = [row for row in rows if "step" in row]
    if [row["step"] for row in updates] != list(range(1, 1001)):
        raise ValueError(f"Incomplete training log: {path}")
    if not all(math.isfinite(row[field]) for row in updates
               for field in ("loss", "action", "alignment", "adapter_gradient", "adapter_update")):
        raise ValueError(f"Non-finite training update: {path}")
    if not all(row["adapter_update"] > 0 for row in updates):
        raise ValueError(f"Missing adapter updates: {path}")
    return rows, updates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    root = args.experiment
    reference = root / "reference-bd"
    reports = {group: load((root if group == "C" else reference) / f"training-{group}/verification.json")
               for group in "BCD"}
    manifest_hash = hashlib.sha256((root / "formal/manifest.json").read_bytes()).hexdigest()
    expected_source = load(reference / "experiment-configuration.json")["source_sha256"]
    for name in ("train_goal.py", "prepare_data.py", "serve_goal.py", "evaluate_goal.py"):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected_source[name]:
            raise ValueError(f"Source differs from the B/D experiment: {name}")
    for group, report in reports.items():
        if (report["group"], report["seed"], report["steps"], report["batch_size"]) != (group, 43, 1000, 1):
            raise ValueError(f"Unexpected training protocol: {group}")
        if report["manifest_sha256"] != manifest_hash:
            raise ValueError(f"Dataset mismatch: {group}")
    for name in ("initial_adapter_sha256", "training_order_sha256", "checkpoint", "val_samples"):
        if len({report[name] for report in reports.values()}) != 1:
            raise ValueError(f"Unpaired training metadata: {name}")
    for name in ("alignment_weight", "block"):
        if reports["C"][name] != reports["D"][name]:
            raise ValueError(f"Alignment configuration differs: {name}")
    if "teacher_position_sha256" in reports["C"]:
        raise ValueError("C must not use an additional teacher position embedding")
    if reports["D"]["teacher_position_sha256"] != hashlib.sha256((reference / "position.npy").read_bytes()).hexdigest():
        raise ValueError("The D reference position table changed")
    records, updates = {}, {}
    for group in "BCD":
        folder = root if group == "C" else reference
        records[group], updates[group] = steps(folder / f"logs/train-{group}.log")
    orders = {group: [(r["episode"], r["frame"]) for r in values] for group, values in updates.items()}
    if orders["B"] != orders["C"] or orders["C"] != orders["D"]:
        raise ValueError("The actual training sample orders differ")
    if not any(row.get("alignment_only_adapter_gradient", 0) > 0 for row in records["C"]):
        raise ValueError("The alignment loss did not reach C adapters")
    result = {"status": "passed", "training_seed": 43, "paired_steps": 1000,
              "identical_initial_adapters": True, "identical_sample_order": True,
              "identical_training_source": True, "C_extra_teacher_position": False,
              "projector_initialization": "Identical make_projector source and seed; deterministic reconstruction",
              "reports": reports}
    (root / "paired-training-verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: value for name, value in result.items() if name != "reports"}), flush=True)


if __name__ == "__main__":
    main()
