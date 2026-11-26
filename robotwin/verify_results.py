"""Independently recount the complete pilot from raw episode records."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile


TASKS = ("pick_dual_bottles", "stack_bowls_two")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-metadata", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.archive_metadata.read_text())
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if digest != metadata["sha256"] or args.archive.stat().st_size != metadata["size_bytes"]:
        raise ValueError("Result archive failed size or SHA256 verification")
    args.output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive) as archive:
        for member in archive.getmembers():
            path = (args.output / member.name).resolve()
            if not path.is_relative_to(args.output.resolve()) or not (member.isfile() or member.isdir()):
                raise ValueError("Unsafe result archive member")
        archive.extractall(args.output, filter="data")
    server = json.loads((args.output / "comparison.json").read_text())
    catalog = json.loads(args.cases.read_text())
    cases = {(row["task"], row["environment_seed"]): row for row in catalog["cases"]}
    assert len(cases) == 20
    groups = {}
    for group in "ABCD":
        rows = [json.loads(line) for line in (args.output / f"eval-{group}/episodes.jsonl").read_text().splitlines()]
        entries = {(row["task"], row["environment_seed"]): row for row in rows}
        if len(entries) != len(rows) or len(rows) != (4 if group == "A" else 20):
            raise ValueError("Duplicate or incomplete episode records")
        if group != "A" and entries.keys() != cases.keys():
            raise ValueError("Evaluation case set differs from the expert catalog")
        for key, row in entries.items():
            if type(row["success"]) is not bool or row["technical_error"] is not None:
                raise ValueError("Invalid success flag or a recorded technical error")
            if row["instruction"] != cases[key]["instruction"] or row["geometry_max_abs_difference"] > 1e-4:
                raise ValueError("Evaluation instruction or initial geometry differs")
            if not 0 < row["steps"] <= row["step_limit"]:
                raise ValueError("Invalid episode action count")
            if not row["success"] and (row["termination"] != "step_limit" or row["steps"] != row["step_limit"]):
                raise ValueError("Unexpected model failure termination")
            if not (args.output / f"eval-{group}" / row["video"]).is_file():
                raise ValueError("A completed episode is missing its video")
        groups[group] = entries
    for key in cases:
        for field in ("policy_seed", "strategy_seed", "instruction", "step_limit", "initial_rgb_sha256"):
            if len({groups[group][key][field] for group in "BCD"}) != 1:
                raise ValueError(f"Unmatched paired evaluation field: {field}")
    tables = {}
    for task in (*TASKS, "all"):
        keys = [key for key in cases if task == "all" or key[0] == task]
        successes = {group: sum(groups[group][key]["success"] for key in keys) for group in "BCD"}
        if successes != server["by_task"][task]["successes"]:
            raise ValueError("Independent counts disagree with the server report")
        comparisons = {}
        for before, after in (("B", "C"), ("C", "D"), ("B", "D")):
            gains = [key for key in keys if not groups[before][key]["success"] and groups[after][key]["success"]]
            losses = [key for key in keys if groups[before][key]["success"] and not groups[after][key]["success"]]
            discordant = len(gains) + len(losses)
            probability = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(len(gains), len(losses)) + 1)) / 2**discordant) if discordant else 1.0
            comparisons[f"{after}-{before}"] = {
                "difference_percentage_points": 100 * (len(gains) - len(losses)) / len(keys),
                "gains": gains, "losses": losses, "exact_mcnemar_two_sided_p": probability}
        tables[task] = {"n_per_group": len(keys), "successes": successes,
                        "success_rate_percent": {group: 100 * value / len(keys) for group, value in successes.items()},
                        "paired_comparisons": comparisons}
    resume_lines = (args.output / "logs/eval-D-resume.log").read_text().splitlines()
    resume = next(json.loads(line) for line in resume_lines if line.startswith('{"status": "resuming"'))
    case_table = [{"task": key[0], "environment_seed": key[1],
                   "groups": {group: {field: groups[group][key][field] for field in ("success", "steps", "video")}
                              for group in "BCD"}} for key in sorted(cases)]
    result = {"passed": True, "archive_sha256": digest, "complete_bcd_episodes": 60,
              "unique_cases": 20, "identical_initial_rgb_cases": 20,
              "original_run_exit": int((args.output / "pilot.exit").read_text()),
              "continuation_exit": int((args.output / "completion.exit").read_text()),
              "completed_D_cases_preserved": resume["completed_episodes"],
              "additional_D_cases": 20 - resume["completed_episodes"],
              "tables": tables, "case_table": case_table,
              "baseline_A": {"episodes": 4, "successes": sum(row["success"] for row in groups["A"].values()),
                             "same_four_cases_successes": {group: sum(groups[group][key]["success"] for key in groups["A"]) for group in "BCD"}},
              "scope": "Two clean tasks, 50 updates, training seed 42 and strategy seed 0; exploratory evidence"}
    if result["continuation_exit"] != 0 or not server["training_controls_passed"] or not server["evaluation_controls_passed"]:
        raise ValueError("Final experiment completion checks failed")
    (args.output / "independent-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "case_table"}))


if __name__ == "__main__":
    main()
