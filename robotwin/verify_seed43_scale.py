"""Verify the fixed-model seed-43 comparison and its expanded paired catalog."""

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from analyze_all_results import audit_trace, compare


TASKS = ("stack_blocks_three", "blocks_ranking_size")
LABELS = ("B43", "C_0_1_43", "C_0_01_43")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    text = path.read_text()
    if not text.endswith("\n"):
        raise ValueError("A JSONL record is incomplete")
    return [json.loads(row) for row in text.splitlines()]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def controls(run):
    for name, expected in read(run / "tools/source-sha256.json").items():
        if digest(run / "tools" / name) != expected:
            raise ValueError("A frozen source changed")
    for name, expected in read(run / "inputs/input-lock.json")["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError("A locked input changed")
    registry = read(run / "inputs/models.json")
    if tuple(m["label"] for m in registry["conditions"]) != LABELS:
        raise ValueError("The three fixed conditions changed")
    for model in registry["conditions"]:
        if model["training_seed"] != 43 or digest(Path(model["adapter"])) != model["sha256"]:
            raise ValueError("An evaluated checkpoint changed")
    return registry


def catalog(run):
    value = read(run / "cases/cases.json")
    expected = hashlib.sha256(json.dumps(value["cases"], sort_keys=True).encode()).hexdigest()
    if not value["passed"] or expected != value["case_catalog_sha256"]:
        raise ValueError("The expanded catalog failed its checksum")
    prior = read(run / "inputs/prior-cases.json")
    cases = {(c["task"], c["environment_seed"]): c for c in value["cases"]}
    if len(cases) != 100:
        raise ValueError("The expanded catalog must contain one hundred states")
    screening = lines(run / "cases/screening.jsonl")
    for task in TASKS:
        selected = [c for c in value["cases"] if c["task"] == task]
        old = [c for c in prior["cases"] if c["task"] == task]
        trials = [c for c in screening if c["task"] == task]
        if len(selected) != 50 or selected[:10] != old or [c["case_index"] for c in selected] != list(range(50)):
            raise ValueError("The retained cases or expanded indices differ")
        accepted = [t["seed"] for t in trials if t["expert_success"]]
        if [c["environment_seed"] for c in selected[10:]] != accepted or len(accepted) != 40:
            raise ValueError("The new cases do not match the declared expert selection")
        if not trials or trials[-1]["seed"] >= 300510 or [t["seed"] for t in trials] != list(range(300010, trials[-1]["seed"] + 1)):
            raise ValueError("The screening sequence skipped a seed or exceeded its budget")
        for case in selected:
            if not case["expert_success"] or len(case["initial_geometry"]) != 35 or not all(math.isfinite(x) for x in case["initial_geometry"]):
                raise ValueError("A frozen case is invalid")
    return value, cases


def records(directory, cases, video_probe=False):
    raw = lines(directory / "episodes.jsonl")
    indexed = {(x["task"], x["environment_seed"]): x for x in raw}
    if len(raw) != len(cases) or indexed.keys() != cases.keys():
        raise ValueError("Missing, duplicate or unexpected evaluation cases")
    for key, row in indexed.items():
        case = cases[key]
        if type(row["success"]) is not bool or row["technical_error"] is not None:
            raise ValueError("An evaluation has a technical error")
        if any(row[k] != case[k] for k in ("instruction", "initial_rgb_sha256", "case_index")):
            raise ValueError("A case image, instruction or index changed")
        if len(row["initial_geometry"]) != 35 or any(not math.isfinite(a) or abs(a-b) > 1e-4 for a,b in zip(row["initial_geometry"], case["initial_geometry"])):
            raise ValueError("A case geometry changed")
        seed = int(np.random.SeedSequence([0, TASKS.index(key[0]), key[1]]).generate_state(1)[0])
        if row["strategy_seed"] != 0 or row["policy_seed"] != seed or row["step_limit"] != 1200:
            raise ValueError("The action budget or paired sampling seed changed")
        if not 0 < row["steps"] <= 1200 or row["termination"] != ("success" if row["success"] else "step_limit") or (not row["success"] and row["steps"] != 1200):
            raise ValueError("The episode termination is inconsistent")
        if not (directory / row["video"]).is_file():
            raise ValueError("An episode video is missing")
        audit_trace(directory, row)
        if video_probe:
            info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames", "-of", "json", str(directory / row["video"])]))["streams"][0]
            if (info["width"], info["height"], int(info["nb_frames"])) != (960, 240, row["steps"]):
                raise ValueError("An episode video differs from its action count")
    report = read(directory / "verification.json")
    if not report["passed"] or report["episodes"] != len(cases) or report["successes"] != sum(x["success"] for x in raw):
        raise ValueError("A summary disagrees with its raw episodes")
    return indexed


def tables(groups, keys):
    output = {}
    for task in (*TASKS, "all"):
        selected = sorted(k for k in keys if task == "all" or k[0] == task)
        counts = {name: sum(rows[k]["success"] for k in selected) for name, rows in groups.items()}
        pairs = (("B43", "C_0_1_43"), ("B43", "C_0_01_43"), ("C_0_1_43", "C_0_01_43"))
        output[task] = {"episodes_per_condition": len(selected), "successes": counts,
                        "success_rate_percent": {k: 100*v/len(selected) for k,v in counts.items()},
                        "paired_comparisons": {f"{b}-{a}": compare(groups[a], groups[b], selected) for a,b in pairs}}
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--condition", choices=LABELS)
    mode.add_argument("--final", action="store_true")
    args = parser.parse_args()
    run = args.run
    registry = controls(run)
    if args.preflight:
        print(json.dumps({"passed": True, "conditions": list(LABELS), "locked_inputs": len(read(run / "inputs/input-lock.json")["sha256"])}))
        return
    value, cases = catalog(run)
    if args.freeze:
        if (run / "case-freeze.json").exists() or (run / "old-lambda").exists():
            raise ValueError("Cases must freeze before new model evaluation")
        result = {"passed": True, "frozen_at": datetime.now().astimezone().isoformat(),
                  "case_file_sha256": digest(run / "cases/cases.json"), "case_catalog_sha256": value["case_catalog_sha256"],
                  "unique_initial_states": 100, "retained_prior_states": 20, "new_states_frozen_before_model_evaluation": 80,
                  "new_case_selection_consulted_model_outcomes": False}
        target = run / "case-freeze.json"
    else:
        freeze = read(run / "case-freeze.json")
        if not freeze["passed"] or freeze["case_file_sha256"] != digest(run / "cases/cases.json"):
            raise ValueError("The expanded catalog changed after freezing")
        old_cases = {k:c for k,c in cases.items() if c["case_index"] < 10}
        if args.pilot:
            groups = {}
            for model in registry["conditions"]:
                directory = Path(model["prior_evaluation"]) if model["prior_evaluation"] else run / "old-lambda/eval-C-0-1-43"
                groups[model["label"]] = records(directory, old_cases, video_probe=True)
            result = {"passed": True, "training_seed": 43, "unique_initial_states": 20, "new_episodes": 20,
                      "by_task": tables(groups, old_cases), "checkpoint_sha256": {m["label"]:m["sha256"] for m in registry["conditions"]}}
            target = run / "old-lambda-comparison.json"
        else:
            selected = [m for m in registry["conditions"] if args.condition is None or m["label"] == args.condition]
            groups = {}
            for model in selected:
                directory = run / model["directory"]
                groups[model["label"]] = records(directory, cases, video_probe=args.final)
                reused = read(directory / "reused-records.json")
                original = Path(reused["source"])
                if digest(original / "episodes.jsonl") != reused["source_records_sha256"]:
                    raise ValueError("The reused source episode log changed")
                raw = lines(directory / "episodes.jsonl")
                if raw[:20] != lines(original / "episodes.jsonl"):
                    raise ValueError("The original twenty records changed during expansion")
                for name, sha in reused["sha256"].items():
                    if digest(directory / name) != sha or digest(original / name) != sha:
                        raise ValueError("A reused video or trace changed")
            if args.condition:
                result = {"passed": True, "condition": args.condition, "episodes": 100,
                          "successes": sum(x["success"] for x in groups[args.condition].values())}
                target = run / f"{args.condition}-verification.json"
            else:
                result = {"passed": True, "training_seed": 43, "episodes": 300, "unique_initial_states": 100,
                          "new_episodes": 260, "technical_errors": 0,
                          "case_catalog_sha256": value["case_catalog_sha256"],
                          "partitions": {"all_fifty_cases_per_task": tables(groups, cases),
                                         "prior_ten_cases_per_task": tables(groups, old_cases),
                                         "additional_forty_cases_per_task": tables(groups, cases.keys()-old_cases.keys())},
                          "checkpoint_sha256": {m["label"]:m["sha256"] for m in registry["conditions"]},
                          "interpretation": "A fixed training seed with paired initial states; the prior twenty states were observed before this extension"}
                target = run / "comparison.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
