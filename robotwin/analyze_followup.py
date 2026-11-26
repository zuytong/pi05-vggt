"""Verify the original-policy extension and the independent B/C repeat."""

import argparse
import hashlib
import json
import math
from pathlib import Path


TASKS = ("pick_dual_bottles", "stack_bowls_two")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def load_episodes(directory, cases, reference=None):
    text = (directory / "episodes.jsonl").read_text()
    if not text.endswith("\n"):
        raise ValueError("The episode log ends with an incomplete record")
    rows = [json.loads(line) for line in text.splitlines()]
    entries = {(row["task"], row["environment_seed"]): row for row in rows}
    if len(rows) != 20 or len(entries) != 20 or entries.keys() != cases.keys():
        raise ValueError("The evaluation contains missing, duplicate, or unknown cases")
    for key, row in entries.items():
        expected = cases[key]
        if type(row["success"]) is not bool or row["technical_error"] is not None:
            raise ValueError("The evaluation has an invalid outcome or a technical error")
        if row["instruction"] != expected["instruction"] or row["strategy_seed"] != 0:
            raise ValueError("The evaluation instruction or strategy seed changed")
        geometry = row["initial_geometry"]
        target = expected["initial_geometry"]
        if len(geometry) != len(target) or not all(
                math.isfinite(a) and abs(a - b) <= 1e-4 for a, b in zip(geometry, target)):
            raise ValueError("The initial geometry differs from the frozen case")
        limit = 400 if key[0] == "pick_dual_bottles" else 900
        if row["step_limit"] != limit or not 0 < row["steps"] <= limit:
            raise ValueError("The action budget or recorded step count changed")
        if row["success"] and row["termination"] != "success":
            raise ValueError("The success flag contradicts the termination reason")
        if not row["success"] and (row["termination"] != "step_limit" or row["steps"] != limit):
            raise ValueError("A model failure did not reach its declared action budget")
        if not (directory / row["video"]).is_file():
            raise ValueError("A completed episode is missing its video")
        if reference is not None:
            for field in ("policy_seed", "instruction", "strategy_seed", "initial_rgb_sha256", "step_limit"):
                if row[field] != reference[key][field]:
                    raise ValueError(f"The paired field differs: {field}")
    return entries


def summarize(groups, comparisons):
    result = {}
    all_keys = sorted(next(iter(groups.values())))
    for task in (*TASKS, "all"):
        keys = [key for key in all_keys if task == "all" or key[0] == task]
        counts = {label: sum(rows[key]["success"] for key in keys) for label, rows in groups.items()}
        paired = {}
        for before, after in comparisons:
            gains = [key for key in keys if not groups[before][key]["success"] and groups[after][key]["success"]]
            losses = [key for key in keys if groups[before][key]["success"] and not groups[after][key]["success"]]
            n = len(gains) + len(losses)
            probability = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(len(gains), len(losses)) + 1)) / 2**n)
            paired[f"{after}-{before}"] = {
                "gains": gains, "losses": losses,
                "difference_percentage_points": 100 * (len(gains) - len(losses)) / len(keys),
                "exact_mcnemar_two_sided_p": probability,
            }
        result[task] = {"episodes_per_group": len(keys), "successes": counts,
                        "success_rate_percent": {label: 100 * count / len(keys) for label, count in counts.items()},
                        "paired_comparisons": paired}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--training-only", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if args.training_only and args.baseline_only:
        raise ValueError("Choose a single verification scope")
    catalog = read_json(args.run / "inputs/cases.json")
    cases = {(row["task"], row["environment_seed"]): row for row in catalog["cases"]}
    if not catalog["passed"] or len(cases) != 20:
        raise ValueError("The frozen case catalog is invalid")
    lock = read_json(args.run / "inputs/input-lock.json")
    for filename, expected in lock["sha256"].items():
        if digest(Path(filename)) != expected:
            raise ValueError(f"A locked experiment input changed: {filename}")
    reference = load_episodes(args.pilot / "eval-B", cases)
    baseline = load_episodes(args.run / "eval-A", cases, reference)
    original = [json.loads(line) for line in (args.pilot / "eval-A/episodes.jsonl").read_text().splitlines()]
    if len(original) != 4 or any(baseline[(row["task"], row["environment_seed"])] != row for row in original):
        raise ValueError("The four original baseline episodes were not preserved")
    groups = {"A": baseline, "B42": reference}
    for group in "CD":
        groups[f"{group}42"] = load_episodes(args.pilot / f"eval-{group}", cases, reference)
    baseline_report = {"passed": True, "preserved_episodes": 4, "additional_episodes": 16,
                       "by_task": summarize(groups, [("A", label) for label in ("B42", "C42", "D42")]),
                       "identical_initial_rgb_cases": 20}
    if args.baseline_only:
        (args.run / "baseline-comparison.json").write_text(json.dumps(baseline_report, indent=2) + "\n")
        print(json.dumps(baseline_report), flush=True)
        return
    training = {group: read_json(args.run / f"train-{group}/verification.json") for group in "BC"}
    old_training = read_json(args.pilot / "training-controls.json")["training"]["B"]
    for field in ("initial_adapter_sha256", "frozen_sha256", "order_sha256", "sample_sequence_sha256",
                  "dataset_manifest_sha256", "seed", "steps"):
        if training["B"][field] != training["C"][field]:
            raise ValueError(f"The B/C training controls differ: {field}")
    for group, report in training.items():
        if not report["passed"] or not report["frozen_unchanged"] or report["seed"] != 43 or report["steps"] != 50:
            raise ValueError("The training run failed verification or changed its budget")
        if report["group"] != group or report["frozen_sha256"] != old_training["frozen_sha256"]:
            raise ValueError("The common frozen backbone changed")
        if report["dataset_manifest_sha256"] != old_training["dataset_manifest_sha256"]:
            raise ValueError("The data split changed between training seeds")
        if report["initial_adapter_sha256"] == old_training["initial_adapter_sha256"]:
            raise ValueError("The new training seed did not change the adapter initialization")
        if report["sample_sequence_sha256"] == old_training["sample_sequence_sha256"]:
            raise ValueError("The independent repeat reused the old sample sequence")
    gradient = training["C"]["alignment_student_gradient"]
    if not math.isfinite(gradient) or gradient <= 0:
        raise ValueError("The VGGT alignment gradient did not reach the student")
    checkpoint_hashes = {group: digest(args.run / f"train-{group}/adapters_0050.npz") for group in "BC"}
    result = {"training_controls_passed": True, "training": training, "adapter_sha256": checkpoint_hashes}
    if args.training_only:
        filename = "training-controls.json"
    else:
        locked = read_json(args.run / "training-controls.json")
        if locked["adapter_sha256"] != checkpoint_hashes:
            raise ValueError("A trained adapter changed during evaluation")
        for group in "BC":
            groups[f"{group}43"] = load_episodes(args.run / f"eval-{group}", cases, reference)
        result.update(evaluation_controls_passed=True, identical_initial_rgb_cases=20,
                      baseline=baseline_report,
                      by_task=summarize(groups, [("B42", "C42"), ("B43", "C43"),
                                                 ("A", "B43"), ("A", "C43")]),
                      scope="Two clean tasks, 50 updates, training seeds 42 and 43, strategy seed 0; exploratory evidence")
        filename = "comparison.json"
    (args.run / filename).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "training"}), flush=True)


if __name__ == "__main__":
    main()
