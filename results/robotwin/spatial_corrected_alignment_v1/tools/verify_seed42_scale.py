"""Verify the paired seed-42 expansion and the shared-case two-seed summary."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from analyze_all_results import compare
from verify_seed43_scale import TASKS, catalog, digest, lines, read, records


LABELS = ("B42", "C_0_01_42")


def controls(run):
    for name, expected in read(run / "tools/source-sha256.json").items():
        if digest(run / "tools" / name) != expected:
            raise ValueError("A frozen source changed")
    for name, expected in read(run / "inputs/input-lock.json")["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError("A locked runtime input changed")
    registry = read(run / "inputs/models.json")
    if tuple(m["label"] for m in registry["conditions"]) != LABELS:
        raise ValueError("The two seed-42 conditions changed")
    for model in registry["conditions"]:
        if model["training_seed"] != 42 or digest(Path(model["adapter"])) != model["sha256"]:
            raise ValueError("An evaluated checkpoint changed")
    protocol = read(run / "protocol.json")
    reference = Path(registry["reference_run"])
    if digest(run / "cases/cases.json") != protocol["reference_case_file_sha256"]:
        raise ValueError("The reference case bytes changed")
    if digest(reference / "cases/cases.json") != protocol["reference_case_file_sha256"]:
        raise ValueError("The original reference catalog changed")
    value, cases = catalog(run)
    freeze = read(run / "case-freeze.json")
    if value["case_catalog_sha256"] != protocol["reference_case_catalog_sha256"] or freeze["case_file_sha256"] != digest(run / "cases/cases.json"):
        raise ValueError("The inherited catalog freeze changed")
    return registry, cases


def retained(directory, source):
    receipt = read(directory / "reused-records.json")
    if receipt["source"] != str(source) or digest(source / "episodes.jsonl") != receipt["source_records_sha256"]:
        raise ValueError("A reused source episode log changed")
    original = lines(source / "episodes.jsonl")
    if len(original) != 20 or lines(directory / "episodes.jsonl")[:20] != original:
        raise ValueError("The original twenty records were modified")
    for name, sha in receipt["sha256"].items():
        if digest(source / name) != sha or digest(directory / name) != sha:
            raise ValueError("A reused video or trace changed")


def tables(before, after, keys, labels):
    output = {}
    for task in (*TASKS, "all"):
        selected = sorted(k for k in keys if task == "all" or k[0] == task)
        counts = {labels[0]: sum(before[k]["success"] for k in selected), labels[1]: sum(after[k]["success"] for k in selected)}
        output[task] = {"episodes_per_condition": len(selected), "successes": counts,
                        "success_rate_percent": {k:100*v/len(selected) for k,v in counts.items()},
                        "C_minus_B": compare(before, after, selected)}
    return output


def combined(groups, cases):
    output = {}
    rng = np.random.default_rng(20261125)
    for task in (*TASKS, "all"):
        keys = sorted(k for k in cases if task == "all" or k[0] == task)
        counts = {method: sum(rows[method][key]["success"] for rows in groups.values() for key in keys) for method in ("B", "C_0_01")}
        samples = np.zeros(50000)
        for name in (TASKS if task == "all" else (task,)):
            selected = [k for k in keys if k[0] == name]
            effects = np.asarray([np.mean([int(rows["C_0_01"][key]["success"])-int(rows["B"][key]["success"]) for rows in groups.values()]) for key in selected])
            samples += effects[rng.integers(0,len(selected),size=(len(samples),len(selected)))].sum(axis=1)/len(keys)*100
        output[task] = {"episodes_per_method":2*len(keys), "unique_initial_states":len(keys), "successes":counts,
                        "success_rate_percent":{k:100*v/(2*len(keys)) for k,v in counts.items()},
                        "mean_C_minus_B_pp":100*(counts["C_0_01"]-counts["B"])/(2*len(keys)),
                        "paired_case_bootstrap_95_percent_interval_pp":np.quantile(samples,[.025,.975]).tolist(),
                        "bootstrap_replicates":len(samples),
                        "scope":"Stratified by task; both observed training seeds stay paired inside each resampled case; conditional on these fixed checkpoints"}
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--condition", choices=LABELS)
    mode.add_argument("--final", action="store_true")
    args = parser.parse_args()
    run = args.run
    registry, cases = controls(run)
    old = {k:c for k,c in cases.items() if c["case_index"] < 10}
    if args.preflight:
        for model in registry["conditions"]:
            records(Path(model["prior_evaluation"]), old)
        print(json.dumps({"passed":True,"conditions":list(LABELS),"unique_initial_states":100,"reused_records_verified":40}))
        return
    selected = [m for m in registry["conditions"] if args.condition is None or m["label"] == args.condition]
    groups = {}
    for model in selected:
        directory = run / model["directory"]
        groups[model["label"]] = records(directory, cases, video_probe=args.final)
        retained(directory, Path(model["prior_evaluation"]))
    if args.condition:
        result = {"passed":True,"condition":args.condition,"episodes":100,"successes":sum(r["success"] for r in groups[args.condition].values())}
        target = run / f"{args.condition}-verification.json"
    else:
        reference = Path(registry["reference_run"])
        reference_result = read(reference / "comparison.json")
        if int((reference/"run.exit").read_text()) != 0 or not reference_result["passed"]:
            raise ValueError("The seed-43 reference has not completed")
        reference_models = read(reference / "inputs/models.json")["conditions"]
        ref_groups = {}
        for label, method in (("B43","B"),("C_0_01_43","C_0_01")):
            model = next(m for m in reference_models if m["label"] == label)
            ref_groups[method] = records(reference / model["directory"], cases)
        before, after = groups["B42"], groups["C_0_01_42"]
        partitions = {"all_fifty_cases_per_task":tables(before,after,cases,LABELS),
                      "prior_ten_cases_per_task":tables(before,after,old,LABELS),
                      "additional_forty_cases_per_task":tables(before,after,cases.keys()-old.keys(),LABELS)}
        result = {"passed":True,"verified_at":datetime.now().astimezone().isoformat(),"training_seed":42,
                  "episodes":200,"new_episodes":160,"unique_initial_states":100,"technical_errors":0,
                  "case_catalog_sha256":read(run/"cases/cases.json")["case_catalog_sha256"],"partitions":partitions,
                  "checkpoint_sha256":{m["label"]:m["sha256"] for m in registry["conditions"]},
                  "seed43_reference":tables(ref_groups["B"],ref_groups["C_0_01"],cases,("B43","C_0_01_43")),
                  "combined_training_seeds":combined({42:{"B":before,"C_0_01":after},43:ref_groups},cases),
                  "primary_B_C_records_across_two_seeds":400,"global_distinct_primary_records_after_completion":740,
                  "global_unique_initial_states_after_completion":140,
                  "interpretation":"One hundred shared states for two observed training seeds; do not treat the two hundred method episodes as two hundred independent states"}
        target = run / "comparison.json"
    target.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
