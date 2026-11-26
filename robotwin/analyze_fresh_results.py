"""Recount the frozen fresh-case rollout and audit its post-action traces."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from analyze_all_results import PAIR_FIELDS, compare, load_condition, read


LABELS = ("A", "B42", "C01_42", "B43", "C01_43")
TASKS = ("stack_blocks_three", "blocks_ranking_size")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def render(run, tables, bootstrap):
    os.environ.setdefault("MPLCONFIGDIR", str(run.parents[3] / "tmp/matplotlib-robotwin"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    colors = ("#64748b", "#2872b5", "#119a8b", "#2872b5", "#119a8b")
    for ax, task, title in zip(axes, (*TASKS, "all"), ("Three blocks", "Size ranking", "Both tasks")):
        table = tables[task]
        for i, label in enumerate(LABELS):
            count = table["successes"][label]
            rate = 100 * count / table["episodes_per_condition"]
            ax.bar(i, rate, color=colors[i], hatch="///" if label.endswith("43") else "", edgecolor="white")
            ax.text(i, rate + 2, f"{count}/{table['episodes_per_condition']}", ha="center", fontsize=10)
        ax.set(title=title, ylim=(0, 111), xticks=range(5), xticklabels=("A", "B42", "C42", "B43", "C43"))
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Success rate (%)")
    fig.suptitle("Fresh paired rollout | C alignment weight = 0.01", fontsize=16, fontweight="bold")
    interval = bootstrap["conditional_case_bootstrap_95_percent_interval_pp"]
    fig.text(.5, .02, f"20 frozen initial states; 500 training updates; policy seed 0. A is evaluated once.\n"
             f"Mean C - B: {bootstrap['mean_C_minus_B_pp']:+.1f} pp; conditional paired-case interval [{interval[0]:.1f}, {interval[1]:.1f}] pp. "
             "Two training seeds; no population-level training-seed claim.", ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .11, 1, .91))
    for extension in ("png", "svg"):
        fig.savefig(run / f"success-rates.{extension}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    registry = read(run / "inputs/models.json")
    if tuple(m["label"] for m in registry["conditions"]) != LABELS:
        raise ValueError("The fixed five-condition registry differs")
    catalog = read(run / "cases/cases.json")
    case_hash = hashlib.sha256(json.dumps(catalog["cases"], sort_keys=True).encode()).hexdigest()
    freeze = read(run / "case-freeze.json")
    if not catalog["passed"] or case_hash != catalog["case_catalog_sha256"] or freeze["case_catalog_sha256"] != case_hash:
        raise ValueError("The catalog digest differs")
    if freeze["case_file_sha256"] != digest(run / "cases/cases.json") or int((run / "fresh.exit").read_text()) != 0:
        raise ValueError("The frozen cases changed or the rollout did not complete")
    cases = {(x["task"], x["environment_seed"]): x for x in catalog["cases"]}
    if len(cases) != 20 or any(sum(k[0] == task for k in cases) != 10 for task in TASKS):
        raise ValueError("Unexpected case counts")
    old = read(run.parent / "spatial_v1/cases/cases.json")["cases"]
    if cases.keys() & {(x["task"], x["environment_seed"]) for x in old}:
        raise ValueError("The fresh test overlaps previous spatial cases")
    for name, expected in read(run / "tools/source-sha256.json").items():
        if digest(run / "tools" / name) != expected:
            raise ValueError("A frozen source changed")
    groups, audits, directories = {}, {}, {}
    for model in registry["conditions"]:
        label = model["label"]
        directory = run / model["directory"]
        directories[label] = directory
        groups[label], audits[label] = load_condition(directory, cases, spatial=True)
        for key, row in groups[label].items():
            expected = int(np.random.SeedSequence([0, TASKS.index(key[0]), key[1]]).generate_state(1)[0])
            if row["policy_seed"] != expected or row["case_index"] != cases[key]["case_index"]:
                raise ValueError("A policy seed or case index differs")
    server = read(run / "comparison.json")
    if not server["passed"] or server["episodes"] != 100:
        raise ValueError("The server report did not pass")
    training_controls = {}
    for seed in (42, 43):
        bpath = run.parent / f"spatial_v1/seed{seed}/train-B/verification.json"
        cpath = run.parent / f"spatial_low_alignment_v1/seed{seed}/train-C/verification.json"
        b, c = read(bpath), read(cpath)
        matched = {field: b[field] == c[field] for field in PAIR_FIELDS}
        if not all(matched.values()) or not b["passed"] or not c["passed"] or b["steps"] != 500 or c["steps"] != 500:
            raise ValueError("The paired training controls differ")
        training_controls[str(seed)] = {"matched_fields": matched, "B_report_sha256": digest(bpath), "C01_report_sha256": digest(cpath)}
    video = read(run / "video-verification.json")
    checked_videos = {x["path"]: x for x in video["records"]}
    if not video["passed"] or len(checked_videos) != 100:
        raise ValueError("Missing video validation")
    for label, rows in groups.items():
        for key, row in rows.items():
            path = str((directories[label] / row["video"]).relative_to(run)).replace("\\", "/")
            stream = checked_videos[path]
            if int(stream["nb_frames"]) != row["steps"] or stream["width"] != 960 or stream["height"] != 240:
                raise ValueError("A video does not match its episode")
    tables = {}
    for task in (*TASKS, "all"):
        keys = sorted(k for k in cases if task == "all" or k[0] == task)
        successes = {label: sum(groups[label][k]["success"] for k in keys) for label in LABELS}
        if successes != server["by_task"][task]["successes"]:
            raise ValueError("Independent counts disagree with the server")
        paired = {}
        for seed in (42, 43):
            name = f"C01_{seed}-B{seed}"
            paired[name] = compare(groups[f"B{seed}"], groups[f"C01_{seed}"], keys)
            if paired[name] != server["by_task"][task]["paired_comparisons"][name]:
                raise ValueError("Independent paired comparisons disagree")
        tables[task] = {"episodes_per_condition": len(keys), "successes": successes,
                        "success_rate_percent": {k: 100*v/len(keys) for k,v in successes.items()}, "paired_comparisons": paired}
    rng = np.random.default_rng(20261124)
    estimates = np.zeros(50000)
    for task in TASKS:
        keys = sorted(k for k in cases if k[0] == task)
        effects = np.asarray([np.mean([int(groups[f"C01_{s}"][k]["success"]) - int(groups[f"B{s}"][k]["success"]) for s in (42, 43)]) for k in keys])
        estimates += effects[rng.integers(0, len(keys), size=(len(estimates), len(keys)))].mean(axis=1) / 2
    mean_difference = float(np.mean([tables["all"]["paired_comparisons"][f"C01_{s}-B{s}"]["difference_percentage_points"] for s in (42, 43)]))
    bootstrap = {"mean_C_minus_B_pp": mean_difference, "replicates": len(estimates), "random_seed": 20261124,
                 "conditional_case_bootstrap_95_percent_interval_pp": (100*np.quantile(estimates, [.025, .975])).tolist(),
                 "scope": "Stratified by task; a resampled case retains both observed training seeds. Conditional on these two checkpoints per method."}
    failures = []
    for label, rows in groups.items():
        for key, row in sorted(rows.items()):
            if not row["success"]:
                failures.append({"condition": label, "task": key[0], "environment_seed": key[1], "steps": row["steps"], **audits[label][key]})
    categories = Counter("geometry_never_satisfied" if x["first_geometry_satisfied_action"] is None else "geometry_reached_without_joint_gripper_success" for x in failures)
    inventory = {str(p.relative_to(run)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": digest(p)}
                 for p in sorted(run.rglob("*")) if p.is_file() and (p.suffix in (".mp4", ".jsonl") or p.name in ("comparison.json", "case-freeze.json", "models.json", "cases.json", "protocol.json", "video-verification.json"))}
    result = {"passed": True, "analyzed_at": datetime.now().astimezone().isoformat(), "episodes": 100,
              "unique_initial_states": 20, "technical_errors": 0, "videos": 100, "video_frames": video["frames"],
              "candidate_alignment_weight": .01, "training_updates": 500, "policy_seed": 0,
              "tables": tables, "bootstrap": bootstrap, "paired_training_controls": training_controls,
              "failure_categories": dict(categories), "failures": failures,
              "input_artifacts": inventory, "failure_final_check_counts": dict(Counter(k for x in failures for k in x["final_failed_checks"])),
              "object_origins_below_0_65m": sum(x["first_object_origin_below_0_65m"] is not None for x in failures)}
    (run / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# Fresh matched-case videos", "", "All five columns use the same initial state and policy sampling seed. C uses alignment weight 0.01.", "",
             "| Task | Environment seed | A | B42 | C42 | B43 | C43 |", "|---|---:|---|---|---|---|---|"]
    for key in sorted(cases):
        cells = []
        for label in LABELS:
            row = groups[label][key]
            path = (directories[label] / row["video"]).relative_to(run).as_posix()
            cells.append(f"[{'success' if row['success'] else 'failure'}; {row['steps']} actions]({path})")
        lines.append(f"| {key[0]} | {key[1]} | " + " | ".join(cells) + " |")
    lines.extend(["", "Videos show pre-action frames; position traces show post-action states.", "", "## Failed episodes", "",
                  "| Condition | Task | Environment seed | Final failed predicates | Geometry ever reached |", "|---|---|---:|---|---|"])
    for x in failures:
        lines.append(f"| {x['condition']} | {x['task']} | {x['environment_seed']} | {', '.join(x['final_failed_checks'])} | {x['first_geometry_satisfied_action']} |")
    (run / "case-tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render(run, tables, bootstrap)
    print(json.dumps({k: result[k] for k in ("passed", "episodes", "videos", "video_frames", "technical_errors", "bootstrap", "failure_categories", "object_origins_below_0_65m")}))


if __name__ == "__main__":
    main()
