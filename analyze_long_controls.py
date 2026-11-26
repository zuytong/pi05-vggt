"""Audit and compare the completed Long B, C, and D evaluations."""

from collections import Counter
import json
from pathlib import Path
import random

from compare_goal import compare, read_episodes


def paired_comparison(groups, left, right):
    by_seed = {}
    differences = {(task, index): [] for task in range(10) for index in range(50)}
    for seed in (0, 1):
        control, treatment = groups[left][seed], groups[right][seed]
        original = compare(control, treatment)
        names = {
            "B_successes": f"{left}_successes", "C_successes": f"{right}_successes",
            "B_to_C_improvement": "improvements", "B_to_C_regression": "regressions",
        }
        by_seed[str(seed)] = {names.get(key, key): value for key, value in original.items()
                              if key not in ("tasks", "flips")}
        for key in differences:
            differences[key].append(int(treatment[key]["success"]) - int(control[key]["success"]))
    task_differences = [[sum(differences[task, index]) / 2 for index in range(50)] for task in range(10)]
    rng = random.Random(42)
    samples = sorted(100 * sum(sum(rng.choices(values, k=50)) for values in task_differences) / 500
                     for _ in range(10000))
    task_rows = []
    for task in range(10):
        task_rows.append({
            "task_id": task, "prompt": groups[left][0][task, 0]["task"],
            "net_success_change": sum(sum(differences[task, index]) for index in range(50)),
            "improved_under_both_policy_seeds": [index for index in range(50) if differences[task, index] == [1, 1]],
            "regressed_under_both_policy_seeds": [index for index in range(50) if differences[task, index] == [-1, -1]],
            "opposite_directions_across_policy_seeds": [index for index in range(50)
                                                        if sorted(differences[task, index]) == [-1, 1]],
        })
    return {
        "left": left, "right": right, "by_policy_seed": by_seed,
        "pooled": {
            "delta_pp": 100 * sum(sum(values) for values in differences.values()) / 1000,
            "initial_state_bootstrap_95_pp": [samples[250], samples[9749]],
            "improvements": sum(row["improvements"] for row in by_seed.values()),
            "regressions": sum(row["regressions"] for row in by_seed.values()),
        }, "tasks": task_rows,
    }


def main():
    repo = Path(__file__).resolve().parent
    root = repo / "results/long"
    groups = {}
    for group in "BCD":
        groups[group] = {}
        for seed, label in enumerate(("formal", "seed1")):
            folder = root / (f"position/D-seed{seed}" if group == "D" else f"{label}/{group}")
            episodes = read_episodes(folder)
            expected = {(task, index) for task in range(10) for index in range(50)}
            assert set(episodes) == expected
            assert all(row["policy_seed"] == seed and row["env_seed"] == 7 for row in episodes.values())
            assert all(1 <= row["steps"] <= 520 and (row["success"] or row["steps"] == 520)
                       for row in episodes.values())
            groups[group][seed] = episodes
        for key, row in groups[group][0].items():
            repeat = groups[group][1][key]
            assert (row["task"], row["env_seed"]) == (repeat["task"], repeat["env_seed"])
            assert row["episode_seed"] != repeat["episode_seed"]
    comparisons = {f"{right}-{left}": paired_comparison(groups, left, right)
                   for left, right in (("B", "C"), ("C", "D"), ("B", "D"))}
    saved = json.loads((root / "position/position-two-seed-comparison.json").read_text())
    assert comparisons["D-C"]["pooled"]["initial_state_bootstrap_95_pp"] == saved["pooled"]["initial_state_bootstrap_95_pp"]
    assert comparisons["D-C"]["pooled"]["delta_pp"] == saved["pooled"]["delta_pp"]
    result = {
        "status": "passed", "rows_audited": 3000, "initial_states_per_seed": 500,
        "successes": {group: {str(seed): sum(row["success"] for row in rows.values())
                              for seed, rows in repeats.items()} for group, repeats in groups.items()},
        "task_successes": {
            group: {str(seed): dict(sorted(Counter(row["task_id"] for row in rows.values() if row["success"]).items()))
                    for seed, rows in repeats.items()} for group, repeats in groups.items()},
        "comparisons": comparisons,
    }
    target = root / "position/three-group-analysis.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"successes": result["successes"], "pooled": {key: row["pooled"] for key, row in comparisons.items()}}, indent=2))


if __name__ == "__main__":
    main()
