"""Independently recount expanded seed-43 episodes and their paired uncertainty."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from analyze_all_results import audit_trace, compare


LABELS = ("B43", "C_0_1_43", "C_0_01_43")
TASKS = ("stack_blocks_three", "blocks_ranking_size")
PAIRS = (("B43", "C_0_1_43"), ("B43", "C_0_01_43"), ("C_0_1_43", "C_0_01_43"))
PARTITIONS = ("all_fifty_cases_per_task", "prior_ten_cases_per_task", "additional_forty_cases_per_task")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    text = path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        raise ValueError("An episode log is incomplete")
    return [json.loads(x) for x in text.splitlines()]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_condition(directory, cases):
    rows = lines(directory / "episodes.jsonl")
    indexed = {(r["task"], r["environment_seed"]): r for r in rows}
    if len(rows) != 100 or indexed.keys() != cases.keys():
        raise ValueError("An expanded condition has missing or duplicate cases")
    audits = {}
    for key, row in indexed.items():
        case = cases[key]
        if type(row["success"]) is not bool or row["technical_error"] is not None:
            raise ValueError("An episode has an invalid outcome or technical error")
        if any(row[k] != case[k] for k in ("instruction", "initial_rgb_sha256", "case_index")):
            raise ValueError("The frozen case identity changed")
        if len(row["initial_geometry"]) != 35 or any(not math.isfinite(a) or abs(a-b) > 1e-4 for a,b in zip(row["initial_geometry"], case["initial_geometry"])):
            raise ValueError("The frozen initial geometry changed")
        expected = int(np.random.SeedSequence([0, TASKS.index(key[0]), key[1]]).generate_state(1)[0])
        if row["strategy_seed"] != 0 or row["policy_seed"] != expected or row["step_limit"] != 1200:
            raise ValueError("The paired sampling seed or action budget changed")
        if not 0 < row["steps"] <= 1200 or row["action_chunks"] != math.ceil(row["steps"] / 50):
            raise ValueError("An episode has an invalid action count")
        if row["termination"] != ("success" if row["success"] else "step_limit") or (not row["success"] and row["steps"] != 1200):
            raise ValueError("An episode termination disagrees with its outcome")
        if not (directory / row["video"]).is_file():
            raise ValueError("An episode video is missing")
        audits[key] = audit_trace(directory, row)
    summary = read(directory / "verification.json")
    if not summary["passed"] or summary["episodes"] != 100 or summary["successes"] != sum(r["success"] for r in rows):
        raise ValueError("A condition summary disagrees with its episodes")
    return indexed, audits


def estimate(groups, keys, seed):
    output = {}
    rng = np.random.default_rng(seed)
    for a,b in PAIRS:
        paired = compare(groups[a], groups[b], keys)
        samples = np.zeros(50000)
        for task in TASKS:
            selected = [k for k in keys if k[0] == task]
            effects = np.asarray([int(groups[b][k]["success"])-int(groups[a][k]["success"]) for k in selected])
            samples += effects[rng.integers(0, len(selected), size=(len(samples), len(selected)))].sum(axis=1) / len(keys) * 100
        output[f"{b}-{a}"] = {**paired, "paired_case_bootstrap_95_percent_interval_pp": np.quantile(samples, [.025,.975]).tolist(),
                              "bootstrap_replicates": len(samples), "scope": "Task-stratified paired cases conditional on the fixed seed-43 checkpoints"}
    return output


def render(run, analysis):
    os.environ.setdefault("MPLCONFIGDIR", str(run.parents[3] / "tmp/matplotlib-robotwin"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    colors = ("#2872b5", "#d48c22", "#119a8b")
    labels = ("B", "C 0.1", "C 0.01")
    tables = analysis["partitions"][PARTITIONS[0]]
    for ax,task,title in zip(axes[0],(*TASKS,"all"),("Three blocks", "Size ranking", "Both tasks")):
        table = tables[task]
        for i,label in enumerate(LABELS):
            count = table["successes"][label]
            rate = table["success_rate_percent"][label]
            ax.bar(i, rate, color=colors[i], width=.67)
            ax.text(i, rate+2, f"{count}/{table['episodes_per_condition']}", ha="center", fontweight="bold")
        ax.set(title=title, ylim=(0,105), xticks=range(3), xticklabels=labels, ylabel="Success rate (%)")
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    ax = axes[1,0]
    for i,label in enumerate(LABELS):
        rates = [analysis["partitions"][p]["all"]["success_rate_percent"][label] for p in (PARTITIONS[1],PARTITIONS[2],PARTITIONS[0])]
        ax.plot(range(3), rates, "o-", color=colors[i], label=labels[i])
    ax.set(title="Prior, additional and combined cases", xticks=range(3), xticklabels=("Prior 20","New 80","All 100"), ylim=(40,85), ylabel="Success rate (%)")
    ax.legend(fontsize=9)
    ax.grid(alpha=.15)
    for ax,partition,title in zip(axes[1,1:],(PARTITIONS[0],PARTITIONS[2]),("Paired differences: all 100 cases", "Paired differences: new 80 cases")):
        estimates = analysis["uncertainty"][partition]
        names = ("C_0_01_43-B43", "C_0_1_43-B43", "C_0_01_43-C_0_1_43")
        for y,name in enumerate(names):
            value = estimates[name]
            point = value["difference_percentage_points"]
            low, high = value["paired_case_bootstrap_95_percent_interval_pp"]
            ax.errorbar(point, y, xerr=[[point-low],[high-point]], fmt="o", capsize=4, color="#334155")
            ax.text(high+.7, y, f"{point:+g}", va="center", fontsize=9)
        ax.axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
        ax.set(title=title, yticks=range(3), yticklabels=("C .01 - B", "C .1 - B", "C .01 - C .1"), xlabel="Difference (percentage points)", ylim=(2.5,-.5), xlim=(-20,22))
        ax.grid(axis="x", alpha=.15)
    fig.suptitle("RoboTwin | training seed 43 | 50 cases per task", fontsize=16, fontweight="bold")
    fig.text(.5,.012,"Three fixed checkpoints; policy seed 0; paired initial states. Error bars are task-stratified paired-case 95% bootstrap intervals.\nIntervals are conditional on these checkpoints; the first 20 cases were observed before the extension.",ha="center",fontsize=9,color="#475569")
    fig.tight_layout(rect=(0,.07,1,.95),h_pad=2.3,w_pad=2.3)
    for ext in ("png","svg"):
        fig.savefig(run / f"success-rates-and-uncertainty.{ext}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    registry = read(run / "inputs/models.json")
    if tuple(m["label"] for m in registry["conditions"]) != LABELS or int((run / "run.exit").read_text()) != 0:
        raise ValueError("Unexpected conditions or incomplete execution")
    catalog = read(run / "cases/cases.json")
    freeze = read(run / "case-freeze.json")
    checksum = hashlib.sha256(json.dumps(catalog["cases"], sort_keys=True).encode()).hexdigest()
    if not catalog["passed"] or checksum != freeze["case_catalog_sha256"] or digest(run / "cases/cases.json") != freeze["case_file_sha256"]:
        raise ValueError("The frozen case catalog changed")
    for name,sha in read(run / "tools/source-sha256.json").items():
        if digest(run / "tools" / name) != sha:
            raise ValueError("A frozen source changed")
    cases = {(c["task"],c["environment_seed"]): c for c in catalog["cases"]}
    if len(cases) != 100 or any(sum(k[0] == task for k in cases) != 50 for task in TASKS):
        raise ValueError("The expanded case counts differ")
    prior = read(run / "inputs/prior-cases.json")["cases"]
    if any(cases[(c["task"],c["environment_seed"])] != c for c in prior):
        raise ValueError("A retained case changed")
    groups, audits, directories = {}, {}, {}
    for model in registry["conditions"]:
        label = model["label"]
        directory = run / model["directory"]
        directories[label] = directory
        groups[label], audits[label] = check_condition(directory, cases)
        origin = run / "old-lambda/eval-C-0-1-43" if label == "C_0_1_43" else run.parent / "spatial_fresh_v1" / ("eval-B43" if label == "B43" else "eval-C01-43")
        original = lines(origin / "episodes.jsonl")
        if lines(directory / "episodes.jsonl")[:20] != original:
            raise ValueError("The reused prefix was modified")
        for row in original:
            for field in ("video","state_trace"):
                if digest(directory/row[field]) != digest(origin/row[field]):
                    raise ValueError("A reused video or trace changed")
    server = read(run / "comparison.json")
    if not server["passed"] or server["episodes"] != 300 or not read(run / "server-final-verification.json")["passed"]:
        raise ValueError("The final server verification failed")
    partitions, uncertainty = {}, {}
    keysets = (sorted(cases), sorted(k for k in cases if cases[k]["case_index"] < 10), sorted(k for k in cases if cases[k]["case_index"] >= 10))
    for i,(name,keys) in enumerate(zip(PARTITIONS,keysets)):
        tables = {}
        for task in (*TASKS,"all"):
            selected = [k for k in keys if task == "all" or k[0] == task]
            counts = {label:sum(rows[k]["success"] for k in selected) for label,rows in groups.items()}
            tables[task] = {"episodes_per_condition":len(selected),"successes":counts,"success_rate_percent":{k:100*v/len(selected) for k,v in counts.items()},
                            "paired_comparisons":{f"{b}-{a}":compare(groups[a],groups[b],selected) for a,b in PAIRS}}
        if tables != server["partitions"][name]:
            raise ValueError("Independent counts or paired cases disagree with the server")
        partitions[name] = tables
        uncertainty[name] = estimate(groups,keys,20261124+i)
    failures = [{"condition":label,"task":key[0],"environment_seed":key[1],"new_case":cases[key]["case_index"]>=10,**audits[label][key]}
                for label,rows in groups.items() for key,row in sorted(rows.items()) if not row["success"]]
    failure_summary = {}
    for label in LABELS:
        selected = [r for r in failures if r["condition"] == label]
        failure_summary[label] = {"failures":len(selected),"geometry_never_satisfied":sum(r["first_geometry_satisfied_action"] is None for r in selected),
                                  "geometry_ever_satisfied":sum(r["first_geometry_satisfied_action"] is not None for r in selected),
                                  "object_origins_below_0_65m":sum(r["first_object_origin_below_0_65m"] is not None for r in selected),
                                  "final_failed_checks":dict(Counter(k for r in selected for k in r["final_failed_checks"]))}
    old_paths = ("followup_43_v1/inputs/cases.json","spatial_v1/cases/cases.json","spatial_fresh_v1/cases/cases.json")
    all_states = set(cases)
    for path in old_paths:
        all_states.update((c["task"],c["environment_seed"]) for c in read(run.parent/path)["cases"])
    if len(all_states) != 140:
        raise ValueError("The global initial-state union differs")
    inventory = {str(p.relative_to(run)).replace("\\","/"):{"bytes":p.stat().st_size,"sha256":digest(p)} for p in sorted(run.rglob("*"))
                 if p.is_file() and (p.suffix in (".mp4",".jsonl") or p.name in ("comparison.json","case-freeze.json","models.json","cases.json","protocol.json"))}
    result = {"passed":True,"analyzed_at":datetime.now().astimezone().isoformat(),"training_seed":43,"policy_seed":0,
              "primary_records":300,"new_primary_records":260,"unique_initial_states":100,"technical_errors":0,
              "total_primary_records_across_history":580,"unique_initial_states_across_history":140,
              "partitions":partitions,"uncertainty":uncertainty,"failure_summary":failure_summary,"failures":failures,
              "input_artifacts":inventory,"scope":"Three fixed training-seed-43 checkpoints; original twenty cases are retained, eighty cases were added"}
    (run / "analysis.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    text = ["# Seed-43 paired videos", "", "C labels show alignment weights. Videos are pre-action; state traces are post-action.","",
            "| Task | Environment seed | Partition | B | C 0.1 | C 0.01 |","|---|---:|---|---|---|---|"]
    for key in sorted(cases):
        cells = []
        for label in LABELS:
            row = groups[label][key]
            path = (directories[label]/row["video"]).relative_to(run).as_posix()
            cells.append(f"[{'success' if row['success'] else 'failure'}; {row['steps']} actions]({path})")
        text.append(f"| {key[0]} | {key[1]} | {'new' if cases[key]['case_index']>=10 else 'prior'} | "+" | ".join(cells)+" |")
    text += ["","## Failed-episode predicates","","Multiple final predicates may fail together.","",
             "| Condition | Task | Seed | Final failed checks | First geometry hit | First object below 0.65 m |","|---|---|---:|---|---:|---:|"]
    for row in failures:
        text.append(f"| {row['condition']} | {row['task']} | {row['environment_seed']} | {', '.join(row['final_failed_checks'])} | {row['first_geometry_satisfied_action']} | {row['first_object_origin_below_0_65m']} |")
    (run/"case-tables.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    render(run,result)
    print(json.dumps({"passed":True,"records":300,"new_records":260,"global_records":580,"unique_states":100,"uncertainty":uncertainty[PARTITIONS[0]],"failure_summary":failure_summary}))


if __name__ == "__main__":
    main()
