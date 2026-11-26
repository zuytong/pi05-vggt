"""Freeze unused expert cases and verify the fresh lower-weight rollout controls."""

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from verify_spatial import records


TASKS = ("stack_blocks_three","blocks_ranking_size")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs(run,registry,condition=None):
    for name,expected in read(run/"tools/source-sha256.json").items():
        if digest(run/"tools"/name) != expected:
            raise ValueError("A frozen rollout source changed")
    for name,expected in read(run/"inputs/input-lock.json")["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError("A locked rollout input changed")
    for model in registry["conditions"]:
        if condition is not None and model["label"] != condition:
            continue
        if model["adapter"] is not None and digest(Path(model["adapter"])) != model["sha256"]:
            raise ValueError("A rollout checkpoint changed")


def catalog(run):
    value = read(run/"cases/cases.json")
    expected = hashlib.sha256(json.dumps(value["cases"],sort_keys=True).encode()).hexdigest()
    if not value["passed"] or expected != value["case_catalog_sha256"]:
        raise ValueError("The fresh expert catalog failed its checksum")
    cases = {(x["task"],x["environment_seed"]):x for x in value["cases"]}
    if len(cases) != 20:
        raise ValueError("The fresh expert case count differs")
    previous = read(Path(read(run/"inputs/models.json")["reference_run"])/"cases/cases.json")
    if cases.keys() & {(x["task"],x["environment_seed"]) for x in previous["cases"]}:
        raise ValueError("The fresh catalog overlaps the previous test cases")
    screening = [json.loads(x) for x in (run/"cases/screening.jsonl").read_text().splitlines()]
    for task in TASKS:
        chosen = [x for x in value["cases"] if x["task"] == task]
        trials = [x for x in screening if x["task"] == task]
        first_ten = [x["seed"] for x in trials if x["expert_success"]][:10]
        if len(chosen) != 10 or [x["case_index"] for x in chosen] != list(range(10)):
            raise ValueError("The per-task fresh case indices differ")
        if [x["environment_seed"] for x in chosen] != first_ten:
            raise ValueError("Fresh cases are not the first ten feasible seeds")
        if not trials or len(trials) > 100 or trials[-1]["seed"] >= 300100:
            raise ValueError("The expert screening exceeded its fixed seed budget")
        if [x["seed"] for x in trials] != list(range(300000,trials[-1]["seed"]+1)):
            raise ValueError("The expert screening sequence skipped an unreported seed")
        for x in chosen:
            if not 300000 <= x["environment_seed"] < 300100 or not x["expert_success"]:
                raise ValueError("A fresh case falls outside its declared selection rule")
            if len(x["initial_geometry"]) != 35 or not all(math.isfinite(n) for n in x["initial_geometry"]):
                raise ValueError("A fresh expert geometry is invalid")
    return value,cases


def compare(before,after,keys):
    gains = [list(k) for k in keys if not before[k]["success"] and after[k]["success"]]
    losses = [list(k) for k in keys if before[k]["success"] and not after[k]["success"]]
    n = len(gains)+len(losses)
    probability = min(1.,2*sum(math.comb(n,k) for k in range(min(len(gains),len(losses))+1))/2**n)
    return {"gains":gains,"losses":losses,"difference_percentage_points":100*(len(gains)-len(losses))/len(keys),
            "exact_mcnemar_two_sided_p_exploratory":probability}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--condition")
    args = parser.parse_args()
    run = args.run
    registry = read(run/"inputs/models.json")
    if [x["label"] for x in registry["conditions"]] != ["A","B42","C01_42","B43","C01_43"]:
        raise ValueError("The fixed five-condition registry changed")
    if args.freeze and args.condition:
        raise ValueError("Choose a single verification mode")
    check_inputs(run,registry,args.condition)
    value,cases = catalog(run)
    if args.freeze:
        if list(run.glob("eval-*")) or (run/"case-freeze.json").exists():
            raise ValueError("The catalog must freeze before any model evaluation")
        result = {"passed":True,"frozen_at":datetime.now().astimezone().isoformat(),"case_catalog_sha256":value["case_catalog_sha256"],
                  "case_file_sha256":digest(run/"cases/cases.json"),"episodes_per_condition":20,
                  "conditions":[x["label"] for x in registry["conditions"]],"expert_trials":len((run/"cases/screening.jsonl").read_text().splitlines()),
                  "no_model_outcomes_consulted":True,"overlap_with_previous_initial_states":0}
        (run/"case-freeze.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result),flush=True)
        return
    freeze = read(run/"case-freeze.json")
    if not freeze["passed"] or freeze["case_file_sha256"] != digest(run/"cases/cases.json"):
        raise ValueError("The fresh catalog changed after freezing")
    selected = [m for m in registry["conditions"] if args.condition is None or m["label"] == args.condition]
    if not selected:
        raise ValueError("An unknown condition was requested")
    groups = {}
    baseline = records(run/"eval-A",cases)
    for model in selected:
        rows = records(run/model["directory"],cases)
        for key,row in rows.items():
            expected = int(np.random.SeedSequence([0,TASKS.index(key[0]),key[1]]).generate_state(1)[0])
            if row["policy_seed"] != expected or row["policy_seed"] != baseline[key]["policy_seed"]:
                raise ValueError("A fresh policy sampling seed changed")
        verification = read(run/model["directory"]/"verification.json")
        if not verification["passed"] or verification["episodes"] != 20 or verification["successes"] != sum(x["success"] for x in rows.values()):
            raise ValueError("An evaluation summary disagrees with its records")
        groups[model["label"]] = rows
    if args.condition:
        result = {"passed":True,"condition":args.condition,"episodes":20,
                  "successes":sum(x["success"] for x in groups[args.condition].values()),
                  "case_catalog_sha256":value["case_catalog_sha256"]}
        (run/f"{args.condition}-verification.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result),flush=True)
        return
    tables = {}
    pairs = [("B42","C01_42"),("B43","C01_43")]+[("A",label) for label in groups if label != "A"]
    for task in (*TASKS,"all"):
        keys = sorted(k for k in cases if task == "all" or k[0] == task)
        counts = {label:sum(rows[k]["success"] for k in keys) for label,rows in groups.items()}
        tables[task] = {"episodes_per_condition":len(keys),"successes":counts,
                        "success_rate_percent":{label:100*n/len(keys) for label,n in counts.items()},
                        "paired_comparisons":{f"{after}-{before}":compare(groups[before],groups[after],keys) for before,after in pairs}}
    result = {"passed":True,"evaluation_controls_passed":True,"episodes":100,"unique_initial_states":20,
              "candidate_alignment_weight":0.01,"strategy_seed":0,"case_catalog_sha256":value["case_catalog_sha256"],
              "by_task":tables,"checkpoint_sha256":{m["label"]:m["sha256"] for m in registry["conditions"] if m["adapter"] is not None},
              "interpretation":"Fresh paired cases; do not infer weight effects by comparing different test sets"}
    (run/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
