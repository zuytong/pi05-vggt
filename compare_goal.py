"""Summarize a paired LIBERO evaluation."""

import argparse
import json
from pathlib import Path
import random


def read_episodes(directory):
    rows = {}
    for line in (directory / "episodes.jsonl").read_text().splitlines():
        item = json.loads(line)
        key = (item["task_id"], item["initial_state"])
        if key in rows:
            raise ValueError(f"Duplicate episode: {key}")
        rows[key] = item
    return rows


def compare(control, aligned):
    if set(control) != set(aligned):
        raise ValueError("Evaluation episode catalogs differ")
    tasks = {}
    for (task, index), left in sorted(control.items()):
        right = aligned[(task, index)]
        for field in ("task", "episode_seed", "policy_seed", "env_seed"):
            if left[field] != right[field]:
                raise ValueError(f"Episode mismatch in {field}")
        tasks.setdefault(task, []).append((left["success"], right["success"]))

    def summarize(pairs):
        left = sum(a for a, _ in pairs)
        right = sum(b for _, b in pairs)
        return {
            "episodes": len(pairs), "B_successes": left, "C_successes": right,
            "B_to_C_improvement": sum(not a and b for a, b in pairs),
            "B_to_C_regression": sum(a and not b for a, b in pairs),
            "delta_pp": 100 * (right - left) / len(pairs),
        }

    result = summarize([pair for pairs in tasks.values() for pair in pairs])
    rng = random.Random(42)
    differences = [[int(b) - int(a) for a, b in pairs] for pairs in tasks.values()]
    estimates = sorted(
        100 * sum(sum(rng.choices(values, k=len(values))) for values in differences) / result["episodes"]
        for _ in range(10000)
    )
    result["paired_bootstrap_95_pp"] = [estimates[250], estimates[9749]]
    result["tasks"] = {
        task: {"prompt": control[(task, 0)]["task"], **summarize(pairs)}
        for task, pairs in tasks.items()
    }
    result["flips"] = [
        {"task_id": task, "initial_state": index, "B": left["success"], "C": aligned[(task, index)]["success"]}
        for (task, index), left in sorted(control.items()) if left["success"] != aligned[(task, index)]["success"]
    ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("control", type=Path)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    control = read_episodes(args.control)
    aligned = read_episodes(args.aligned)
    result = compare(control, aligned)
    if args.baseline:
        baseline = read_episodes(args.baseline)
        if set(baseline) != {(task, index) for task in range(10) for index in range(50)}:
            raise ValueError("Expected all 500 baseline episodes")
        result["A_successes"] = sum(row["success"] for row in baseline.values())
        result["comparisons_vs_A"] = {}
        for group, episodes in (("B", control), ("C", aligned)):
            pair = compare(baseline, episodes)
            result["comparisons_vs_A"][group] = {
                "delta_pp": pair["delta_pp"],
                "paired_bootstrap_95_pp": pair["paired_bootstrap_95_pp"],
                "A_failure_to_success": pair["B_to_C_improvement"],
                "A_success_to_failure": pair["B_to_C_regression"],
            }
        for task, task_result in result["tasks"].items():
            task_result["A_successes"] = sum(baseline[task, index]["success"] for index in range(50))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("tasks", "flips")}, indent=2))


if __name__ == "__main__":
    main()
