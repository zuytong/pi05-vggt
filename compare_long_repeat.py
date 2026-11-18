"""Compare fixed LIBERO policies across two evaluation sampling seeds."""

import argparse
from pathlib import Path
import json
import random

from compare_goal import compare, read_episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    expected = {(task, index) for task in range(10) for index in range(50)}
    by_seed = {}
    differences = {key: [] for key in expected}
    previous = None
    for seed, label in enumerate(("formal", "seed1")):
        control, aligned = (read_episodes(args.experiment / f"eval-{label}-{group}") for group in "BC")
        if set(control) != expected or set(aligned) != expected:
            raise ValueError(f"Seed {seed} must contain all 500 initial states per group")
        if any(row["policy_seed"] != seed for data in (control, aligned) for row in data.values()):
            raise ValueError(f"Unexpected policy seed in {label}")
        if previous is not None:
            for key, row in control.items():
                original = previous[key]
                if (row["task"], row["env_seed"]) != (original["task"], original["env_seed"]):
                    raise ValueError(f"Task or environment seed changed: {key}")
            if all(control[key]["episode_seed"] == previous[key]["episode_seed"] for key in expected):
                raise ValueError("Episode seeds were not changed")
        by_seed[str(seed)] = compare(control, aligned)
        for key in expected:
            differences[key].append(int(aligned[key]["success"]) - int(control[key]["success"]))
        previous = control

    # Keep both sampling repeats for an initial state together when resampling.
    tasks = [[sum(differences[task, index]) / 2 for index in range(50)] for task in range(10)]
    rng = random.Random(42)
    estimates = sorted(
        100 * sum(sum(rng.choices(values, k=len(values))) for values in tasks) / len(expected)
        for _ in range(10000)
    )
    result = {
        "unique_initial_states": len(expected),
        "episodes_per_group": 2 * len(expected),
        "by_policy_seed": by_seed,
        "pooled": {
            "B_successes": sum(row["B_successes"] for row in by_seed.values()),
            "C_successes": sum(row["C_successes"] for row in by_seed.values()),
            "delta_pp": 100 * sum(map(sum, tasks)) / len(expected),
            "initial_state_bootstrap_95_pp": [estimates[250], estimates[9749]],
        },
    }
    partial = args.output.with_suffix(".part")
    partial.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    partial.replace(args.output)
    print(json.dumps({**result["pooled"], "unique_initial_states": len(expected)}))


if __name__ == "__main__":
    main()
