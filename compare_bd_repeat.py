"""Compare independently trained B/D policies on the paired Long catalog."""

import argparse
import json
from pathlib import Path
import random

from compare_goal import compare, read_episodes


def rename(pair):
    names = {"C_successes": "D_successes", "B_to_C_improvement": "B_to_D_improvement",
             "B_to_C_regression": "B_to_D_regression"}
    result = {names.get(key, key): value for key, value in pair.items() if key not in ("tasks", "flips")}
    result["tasks"] = {task: {names.get(key, key): value for key, value in row.items()}
                       for task, row in pair["tasks"].items()}
    result["flips"] = [{"task_id": row["task_id"], "initial_state": row["initial_state"],
                        "B": row["B"], "D": row["C"]} for row in pair["flips"]]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expected = {(task, index) for task in range(10) for index in range(50)}
    differences = {key: [] for key in expected}
    by_seed = {}
    previous = None
    for seed in (0, 1):
        control = read_episodes(args.experiment / f"eval-seed{seed}-B")
        treatment = read_episodes(args.experiment / f"eval-seed{seed}-D")
        assert set(control) == set(treatment) == expected
        assert all(row["policy_seed"] == seed and row["env_seed"] == 7
                   for group in (control, treatment) for row in group.values())
        if previous is not None:
            assert all((row["task"], row["env_seed"]) == (previous[key]["task"], previous[key]["env_seed"])
                       and row["episode_seed"] != previous[key]["episode_seed"] for key, row in control.items())
        by_seed[str(seed)] = rename(compare(control, treatment))
        for key in expected:
            differences[key].append(int(treatment[key]["success"]) - int(control[key]["success"]))
        previous = control
    tasks = [[sum(differences[task, index]) / 2 for index in range(50)] for task in range(10)]
    rng = random.Random(42)
    draws = sorted(100 * sum(sum(rng.choices(values, k=50)) for values in tasks) / 500 for _ in range(10000))
    result = {
        "training_seed": 43, "episodes_per_group": 1000, "unique_initial_states": 500,
        "by_policy_seed": by_seed,
        "pooled": {
            "B_successes": sum(row["B_successes"] for row in by_seed.values()),
            "D_successes": sum(row["D_successes"] for row in by_seed.values()),
            "delta_pp": 100 * sum(sum(values) for values in differences.values()) / 1000,
            "initial_state_bootstrap_95_pp": [draws[250], draws[9749]],
        },
    }
    partial = args.output.with_suffix(".part")
    partial.write_text(json.dumps(result, indent=2) + "\n")
    partial.replace(args.output)
    print(json.dumps(result["pooled"]), flush=True)


if __name__ == "__main__":
    main()
