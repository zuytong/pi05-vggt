"""Verify paired controls and summarize every small RoboTwin evaluation."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    training = {group: json.loads((args.run / f"train-{group}/verification.json").read_text()) for group in "BCD"}
    for key in ("initial_adapter_sha256", "frozen_sha256", "order_sha256", "sample_sequence_sha256",
                "dataset_manifest_sha256", "seed", "steps"):
        if len({json.dumps(value[key]) for value in training.values()}) != 1:
            raise ValueError(f"Unpaired training control: {key}")
    if training["C"]["initial_projector_sha256"] != training["D"]["initial_projector_sha256"]:
        raise ValueError("C and D started with different projector parameters")
    if not all(value["passed"] and value["frozen_unchanged"] for value in training.values()):
        raise ValueError("A training verification failed")
    if not all(training[group]["alignment_student_gradient"] > 0 for group in "CD"):
        raise ValueError("The alignment gradient did not reach both student controls")
    checkpoints = {group: hashlib.sha256((args.run / f"train-{group}/adapters_0050.npz").read_bytes()).hexdigest()
                   for group in "BCD"}
    report = {"training_controls_passed": True, "training": training, "adapter_sha256": checkpoints}
    if not args.training_only:
        locked = json.loads((args.run / "training-controls.json").read_text())
        if locked["adapter_sha256"] != checkpoints:
            raise ValueError("A policy checkpoint changed during evaluation")
        episodes = {}
        for group in "BCD":
            records = [json.loads(line) for line in (args.run / f"eval-{group}/episodes.jsonl").read_text().splitlines()]
            if len(records) != 20 or any(record["technical_error"] for record in records):
                raise ValueError(f"Incomplete or technically invalid evaluation: {group}")
            episodes[group] = {(record["task"], record["environment_seed"]): record for record in records}
        if not (episodes["B"].keys() == episodes["C"].keys() == episodes["D"].keys()):
            raise ValueError("The groups evaluated different cases")
        for case in episodes["B"]:
            for field in ("instruction", "policy_seed", "strategy_seed", "step_limit"):
                if len({episodes[group][case][field] for group in "BCD"}) != 1:
                    raise ValueError(f"Unpaired evaluation field: {field}")
        report["by_task"] = {}
        for task in ("pick_dual_bottles", "stack_bowls_two", "all"):
            keys = [key for key in episodes["B"] if task == "all" or key[0] == task]
            counts = {group: sum(episodes[group][key]["success"] for key in keys) for group in "BCD"}
            comparisons = {}
            for first, second in (("B", "C"), ("C", "D"), ("B", "D")):
                gains = sum(not episodes[first][key]["success"] and episodes[second][key]["success"] for key in keys)
                losses = sum(episodes[first][key]["success"] and not episodes[second][key]["success"] for key in keys)
                comparisons[f"{second}-{first}"] = {"gains": gains, "losses": losses,
                                                     "difference_percentage_points": 100 * (gains - losses) / len(keys)}
            report["by_task"][task] = {"episodes_per_group": len(keys), "successes": counts, "comparisons": comparisons}
        report["evaluation_controls_passed"] = True
        report["identical_initial_rgb_cases"] = sum(
            len({episodes[group][key]["initial_rgb_sha256"] for group in "BCD"}) == 1
            for key in episodes["B"])
        report["scope"] = "Ten cases per task, one training seed, one policy seed; exploratory pipeline check"
    (args.run / ("training-controls.json" if args.training_only else "comparison.json")).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "training"}), flush=True)


if __name__ == "__main__":
    main()
