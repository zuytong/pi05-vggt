"""Compare VGGT supervision with and without added teacher position embeddings."""

import argparse
import json
from pathlib import Path
import random

from compare_goal import compare, read_episodes


def relabel(pair):
    names = {
        "B_successes": "C_successes", "C_successes": "D_successes",
        "B_to_C_improvement": "C_to_D_improvement", "B_to_C_regression": "C_to_D_regression",
    }
    result = {names.get(key, key): value for key, value in pair.items() if key not in ("tasks", "flips")}
    result["tasks"] = {
        task: {names.get(key, key): value for key, value in row.items()} for task, row in pair["tasks"].items()
    }
    result["flips"] = [
        {"task_id": row["task_id"], "initial_state": row["initial_state"], "C": row["B"], "D": row["C"]}
        for row in pair["flips"]
    ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expected = {(task, index) for task in range(10) for index in range(50)}
    differences = {key: [] for key in expected}
    by_seed = {}
    for seed, label in enumerate(("formal", "seed1")):
        control = read_episodes(args.experiment / f"eval-{label}-C")
        treatment = read_episodes(args.experiment / f"eval-position-seed{seed}-D")
        if set(control) != expected or set(treatment) != expected:
            raise ValueError("Both groups require the full 500-state catalog")
        if any(row["policy_seed"] != seed for group in (control, treatment) for row in group.values()):
            raise ValueError("Unexpected policy seed")
        by_seed[str(seed)] = relabel(compare(control, treatment))
        for key in expected:
            differences[key].append(int(treatment[key]["success"]) - int(control[key]["success"]))
    tasks = [[sum(differences[task, index]) / 2 for index in range(50)] for task in range(10)]
    rng = random.Random(42)
    estimates = sorted(
        100 * sum(sum(rng.choices(values, k=len(values))) for values in tasks) / len(expected)
        for _ in range(10000)
    )
    result = {
        "unique_initial_states": 500, "episodes_per_group": 1000, "by_policy_seed": by_seed,
        "pooled": {
            "C_successes": sum(row["C_successes"] for row in by_seed.values()),
            "D_successes": sum(row["D_successes"] for row in by_seed.values()),
            "delta_pp": 100 * sum(map(sum, tasks)) / len(expected),
            "initial_state_bootstrap_95_pp": [estimates[250], estimates[9749]],
        },
    }
    partial = args.output.with_suffix(".part")
    partial.write_text(json.dumps(result, indent=2) + "\n")
    partial.replace(args.output)
    print(json.dumps(result["pooled"]), flush=True)


if __name__ == "__main__":
    main()
