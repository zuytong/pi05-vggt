"""Compare C43 with the preserved paired controls and the previous C/D result."""

import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_long_controls import paired_comparison
from compare_goal import read_episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    root = args.experiment
    groups = {}
    expected = {(task, initial) for task in range(10) for initial in range(50)}
    for group in "BCD":
        groups[group] = {}
        for seed in (0, 1):
            rows = read_episodes(root / f"eval-seed{seed}-{group}")
            if set(rows) != expected:
                raise ValueError(f"Incomplete state catalog: {group}, {seed}")
            if not all(row["policy_seed"] == seed and row["env_seed"] == 7 and
                       1 <= row["steps"] <= 520 and (row["success"] or row["steps"] == 520)
                       for row in rows.values()):
                raise ValueError(f"Unexpected evaluation protocol: {group}, {seed}")
            groups[group][seed] = rows
    comparisons = {f"{right}-{left}": paired_comparison(groups, left, right)
                   for left, right in (("C", "D"), ("B", "C"), ("B", "D"))}
    flips = {}
    for left, right in (("C", "D"), ("B", "C")):
        flips[f"{right}-{left}"] = [
            {"policy_seed": seed, "task_id": task, "initial_state": initial,
             left: groups[left][seed][task, initial]["success"],
             right: groups[right][seed][task, initial]["success"]}
            for seed in (0, 1) for task, initial in sorted(expected)
            if groups[left][seed][task, initial]["success"] != groups[right][seed][task, initial]["success"]
        ]
    old = json.loads((root / "reference-position/position-two-seed-comparison.json").read_text())
    old_bd = json.loads((root / "reference-bd/bd-two-seed-comparison.json").read_text())
    if comparisons["D-B"]["pooled"]["delta_pp"] != old_bd["pooled"]["delta_pp"]:
        raise ValueError("The preserved B/D comparison changed")
    result = {"status": "passed", "training_seed": 43, "primary_comparison": "D-C",
              "episodes_per_group": 1000, "unique_initial_states": 500,
              "successes": {group: {str(seed): sum(row["success"] for row in rows.values())
                                    for seed, rows in repeats.items()} for group, repeats in groups.items()},
              "task_successes": {group: {str(seed): dict(sorted(Counter(row["task_id"] for row in rows.values()
                                                                          if row["success"]).items()))
                                          for seed, rows in repeats.items()} for group, repeats in groups.items()},
              "comparisons": comparisons, "flips": flips,
              "previous_training_seed_42_D_minus_C": old["pooled"],
              "interval_scope": "Fixed checkpoints; initial-state clusters retain both policy seeds; not a confidence interval over training seeds"}
    target = root / "bcd-followup-comparison.json"
    partial = target.with_suffix(".part")
    partial.write_text(json.dumps(result, indent=2) + "\n")
    partial.replace(target)
    print(json.dumps({"successes": result["successes"],
                      "pooled": {name: pair["pooled"] for name, pair in comparisons.items()}}), flush=True)


if __name__ == "__main__":
    main()
