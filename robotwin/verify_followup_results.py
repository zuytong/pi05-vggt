"""Independently recount the collected RoboTwin follow-up and paired cases."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    metadata = read_json(args.archive.with_name(args.archive.name + ".sha256.json"))
    if (args.archive.stat().st_size != metadata["size_bytes"] or
            hashlib.sha256(args.archive.read_bytes()).hexdigest() != metadata["sha256"]):
        raise ValueError("The result archive failed its size or checksum validation")
    server_check = read_json(args.run / "server-collection-verification.json")
    if not server_check["passed"] or server_check["followup_exit"] != 0:
        raise ValueError("The server verification or completion check failed")
    if hashlib.sha256((args.run / "comparison.json").read_bytes()).hexdigest() != server_check["comparison_sha256"]:
        raise ValueError("The collected comparison differs from the server checksum")
    source = args.run / "tools"
    for name, expected in read_json(source / "source-sha256.json").items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError("A collected source snapshot differs from its manifest")
    catalog = read_json(args.run / "inputs/cases.json")
    if hashlib.sha256(json.dumps(catalog["cases"], sort_keys=True).encode()).hexdigest() != catalog["case_catalog_sha256"]:
        raise ValueError("The fixed case catalog failed its checksum validation")
    cases = {(row["task"], row["environment_seed"]): row for row in catalog["cases"]}
    if len(cases) != 20 or not catalog["passed"]:
        raise ValueError("The fixed cases are incomplete")
    groups = {}
    locations = {"A": args.run / "eval-A", "B42": args.pilot / "eval-B",
                 "C42": args.pilot / "eval-C", "D42": args.pilot / "eval-D",
                 "B43": args.run / "eval-B", "C43": args.run / "eval-C"}
    for label, directory in locations.items():
        text = (directory / "episodes.jsonl").read_text()
        if not text.endswith("\n"):
            raise ValueError("A collected log ends in a partial record")
        rows = [json.loads(line) for line in text.splitlines()]
        indexed = {(row["task"], row["environment_seed"]): row for row in rows}
        if len(rows) != 20 or indexed.keys() != cases.keys():
            raise ValueError("The collected evaluation has missing or duplicate cases")
        for key, row in indexed.items():
            expected = cases[key]
            if type(row["success"]) is not bool or row["technical_error"] is not None:
                raise ValueError("The collected evaluation has an invalid outcome or technical error")
            if row["strategy_seed"] != 0 or row["instruction"] != expected["instruction"]:
                raise ValueError("The strategy seed or task instruction changed")
            initial = row["initial_geometry"]
            target = expected["initial_geometry"]
            if len(initial) != len(target) or any(not math.isfinite(x) or abs(x-y) > 1e-4 for x, y in zip(initial, target)):
                raise ValueError("The initial geometry differs from the fixed case")
            limit = 400 if key[0] == "pick_dual_bottles" else 900
            if row["step_limit"] != limit or not 0 < row["steps"] <= limit:
                raise ValueError("The evaluation action budget changed")
            if row["termination"] != ("success" if row["success"] else "step_limit"):
                raise ValueError("An outcome contradicts its termination reason")
            if not row["success"] and row["steps"] != limit:
                raise ValueError("A failed case did not exhaust its action budget")
            if not (directory / row["video"]).is_file():
                raise ValueError("The video of a completed case is missing")
        verification = read_json(directory / "verification.json")
        if not verification["passed"] or verification["episodes"] != 20 or verification["successes"] != sum(r["success"] for r in rows):
            raise ValueError("An evaluation verification disagrees with the raw records")
        groups[label] = indexed
    for key in cases:
        for field in ("initial_rgb_sha256", "policy_seed", "strategy_seed", "instruction", "step_limit"):
            if len({rows[key][field] for rows in groups.values()}) != 1:
                raise ValueError(f"The paired case field differs across models: {field}")
    original = [json.loads(line) for line in (args.pilot / "eval-A/episodes.jsonl").read_text().splitlines()]
    if len(original) != 4 or any(groups["A"][(row["task"], row["environment_seed"])] != row for row in original):
        raise ValueError("An original baseline record was changed")
    training = {group: read_json(args.run / f"train-{group}/verification.json") for group in "BC"}
    old = read_json(args.pilot / "training-controls.json")["training"]["B"]
    for field in ("initial_adapter_sha256", "frozen_sha256", "sample_sequence_sha256", "order_sha256", "dataset_manifest_sha256"):
        if training["B"][field] != training["C"][field]:
            raise ValueError("The B/C training pair was not controlled")
    for group, report in training.items():
        if not report["passed"] or not report["frozen_unchanged"] or report["group"] != group or report["seed"] != 43 or report["steps"] != 50:
            raise ValueError("A training run changed its scope or failed verification")
        if report["frozen_sha256"] != old["frozen_sha256"] or report["dataset_manifest_sha256"] != old["dataset_manifest_sha256"]:
            raise ValueError("The original backbone or dataset split changed")
        if report["initial_adapter_sha256"] == old["initial_adapter_sha256"] or report["sample_sequence_sha256"] == old["sample_sequence_sha256"]:
            raise ValueError("The independent training seed did not change initialization and sampling")
    if not math.isfinite(training["C"]["alignment_student_gradient"]) or training["C"]["alignment_student_gradient"] <= 0:
        raise ValueError("The auxiliary supervision did not reach the student")
    server = read_json(args.run / "comparison.json")
    pairs = [("B42", "C42"), ("B43", "C43"), ("A", "B42"), ("A", "C42"),
             ("A", "D42"), ("A", "B43"), ("A", "C43")]
    tables = {}
    for task in ("pick_dual_bottles", "stack_bowls_two", "all"):
        keys = sorted(key for key in cases if task == "all" or key[0] == task)
        counts = {label: sum(records[key]["success"] for key in keys) for label, records in groups.items()}
        if counts != server["by_task"][task]["successes"]:
            raise ValueError("The independent counts disagree with the server report")
        comparisons = {}
        for before, after in pairs:
            gains = [key for key in keys if not groups[before][key]["success"] and groups[after][key]["success"]]
            losses = [key for key in keys if groups[before][key]["success"] and not groups[after][key]["success"]]
            n = len(gains) + len(losses)
            p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(len(gains), len(losses)) + 1)) / 2**n)
            comparisons[f"{after}-{before}"] = {"gains": gains, "losses": losses,
                "difference_percentage_points": 100 * (len(gains) - len(losses)) / len(keys),
                "exact_mcnemar_two_sided_p": p}
        tables[task] = {"n_per_group": len(keys), "successes": counts,
                        "success_rate_percent": {label: 100 * count / len(keys) for label, count in counts.items()},
                        "paired_comparisons": comparisons}
    all_counts = tables["all"]["successes"]
    output = {"passed": True, "archive_sha256": metadata["sha256"], "server_input_files_verified": server_check["input_files_verified"],
              "new_episodes_completed": 56, "baseline_original_episodes_preserved": 4,
              "distinct_model_case_records": 120, "identical_initial_rgb_cases_all_six_conditions": 20,
              "tables": tables, "training_seed_means_descriptive": {
                  "B": (all_counts["B42"] + all_counts["B43"]) / 40 * 100,
                  "C": (all_counts["C42"] + all_counts["C43"]) / 40 * 100,
                  "independent_initial_states": 20, "independent_training_seeds": 2},
              "same_outcomes_as_A": {label: all(row["success"] == groups["A"][key]["success"] for key, row in rows.items())
                                     for label, rows in groups.items() if label != "A"},
              "case_table": [{"task": key[0], "environment_seed": key[1],
                              "groups": {label: {field: rows[key][field] for field in ("success", "steps", "video")}
                                         for label, rows in groups.items()}} for key in sorted(cases)],
              "scope": "Two clean tasks, twenty repeated initial states, two training seeds, fifty updates, strategy seed zero"}
    if int((args.run / "followup.exit").read_text()) != 0 or not server["training_controls_passed"] or not server["evaluation_controls_passed"]:
        raise ValueError("The follow-up did not complete successfully")
    (args.run / "independent-analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key not in ("case_table", "tables")}))


if __name__ == "__main__":
    main()
