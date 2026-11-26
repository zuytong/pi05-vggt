"""Verify the spatial baseline gate, data provenance and paired controls."""

import argparse
import hashlib
import json
import math
from pathlib import Path


TASKS = ("stack_blocks_three", "blocks_ranking_size")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def records(directory, cases):
    text = (directory / "episodes.jsonl").read_text()
    if not text.endswith("\n"):
        raise ValueError("The episode log has an incomplete final record")
    rows = [json.loads(line) for line in text.splitlines()]
    indexed = {(row["task"], row["environment_seed"]): row for row in rows}
    if len(rows) != 20 or indexed.keys() != cases.keys():
        raise ValueError("Missing, duplicate or unexpected evaluation cases")
    for key, row in indexed.items():
        if type(row["success"]) is not bool or row["technical_error"] is not None:
            raise ValueError("A recorded episode has a technical error or invalid outcome")
        case = cases[key]
        for field in ("instruction", "initial_rgb_sha256", "case_index"):
            if row[field] != case[field]:
                raise ValueError("A frozen evaluation case changed")
        if len(row["initial_geometry"]) != 35 or len(case["initial_geometry"]) != 35:
            raise ValueError("The state must contain fourteen joints and three object poses")
        if any(not math.isfinite(a) or abs(a-b)>1e-4 for a,b in zip(row["initial_geometry"],case["initial_geometry"])):
            raise ValueError("The initial geometry does not match the frozen case")
        if row["strategy_seed"] != 0 or row["step_limit"] != 1200 or not 0 < row["steps"] <= 1200:
            raise ValueError("The strategy seed or action budget changed")
        if row["termination"] != ("success" if row["success"] else "step_limit") or (not row["success"] and row["steps"] != 1200):
            raise ValueError("The episode outcome contradicts its termination")
        if not (directory / row["video"]).is_file():
            raise ValueError("A completed episode is missing its video")
        trace = [json.loads(line) for line in (directory / row["state_trace"]).read_text().splitlines()]
        if [value["action"] for value in trace] != list(range(1,row["steps"]+1)):
            raise ValueError("The object-state trace is incomplete")
        if any(len(value["objects"]) != 3 for value in trace):
            raise ValueError("The diagnostic trace is missing an object")
    return indexed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mode", choices=("gate", "data", "training", "comparison"), required=True)
    parser.add_argument("--seed", type=int, choices=(42,43))
    args = parser.parse_args()
    run = args.run
    for name, expected in read(run/"tools/source-sha256.json").items():
        if digest(run/"tools"/name) != expected:
            raise ValueError("A frozen source file changed")
    for name, expected in read(run/"inputs/input-lock.json")["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError("A locked runtime input changed")
    if args.mode == "data":
        dataset = run/"data"
        manifest = read(dataset/"manifest.json")
        teacher = read(dataset/"teacher-verification.json")
        exported = read(dataset/"sample-export.json")
        if not teacher["passed"] or not exported["passed"] or teacher["samples"] != 240 or exported["count"] != 240:
            raise ValueError("The prepared samples or teacher targets are incomplete")
        if teacher["source_manifest_sha256"] != digest(dataset/"manifest.json"):
            raise ValueError("The teacher cache references another manifest")
        seen = set()
        for task in TASKS:
            for partition,count in (("train",20),("validation",10)):
                episodes=[e for e in manifest["episodes"] if e["task"]==task and e["partition"]==partition]
                if len(episodes)!=count:
                    raise ValueError("Unexpected trajectory split size")
                for episode in episodes:
                    key=(task,episode["path"])
                    if key in seen or digest(dataset/episode["path"]) != episode["sha256"]:
                        raise ValueError("A demonstration overlaps splits or failed its checksum")
                    seen.add(key)
        for item in teacher["files"]:
            if digest(dataset/"teacher"/item["file"]) != item["sha256"]:
                raise ValueError("A teacher target checksum differs")
        for item in exported["files"]:
            if digest(dataset/item["path"]) != item["sha256"]:
                raise ValueError("An exported sample checksum differs")
        result={"passed":True,"trajectories":60,"samples":240,"manifest_sha256":digest(dataset/"manifest.json")}
        filename="data-verification.json"
    else:
        catalog=read(run/"cases/cases.json")
        if not catalog["passed"] or hashlib.sha256(json.dumps(catalog["cases"],sort_keys=True).encode()).hexdigest()!=catalog["case_catalog_sha256"]:
            raise ValueError("The fixed expert catalog failed verification")
        cases={(row["task"],row["environment_seed"]):row for row in catalog["cases"]}
        if len(cases)!=20 or any(sum(key[0]==task for key in cases)!=10 for task in TASKS):
            raise ValueError("The fixed case counts differ")
        baseline=records(run/"eval-A",cases)
        if args.mode=="gate":
            counts={task:sum(row["success"] for key,row in baseline.items() if key[0]==task) for task in TASKS}
            eligible=all(count>0 for count in counts.values()) and any(count<=8 for count in counts.values())
            reason="headroom_available" if eligible else ("zero_success_requires_diagnosis" if 0 in counts.values() else "baseline_near_ceiling")
            result={"passed":True,"proceed_to_training":eligible,"reason":reason,"successes":counts,"episodes_per_task":10}
            filename="baseline-gate.json"
        else:
            seeds=[args.seed] if args.mode=="training" else [42,43]
            if seeds==[None]:
                raise ValueError("Training verification requires a seed")
            training={}
            for seed in seeds:
                pair={group:read(run/f"seed{seed}/train-{group}/verification.json") for group in "BC"}
                for field in ("seed","steps","initial_adapter_sha256","frozen_sha256","order_sha256","sample_sequence_sha256","dataset_manifest_sha256"):
                    if pair["B"][field]!=pair["C"][field]:
                        raise ValueError("The B/C training controls differ")
                for group,value in pair.items():
                    if not value["passed"] or not value["frozen_unchanged"] or value["group"]!=group or value["seed"]!=seed or value["steps"]!=500:
                        raise ValueError("A training run failed or changed its scope")
                    if value["frozen_sha256"]!="adc40c9dd231f0fadc112ebc0e5012ca3364808feda6abf3b1c52c2b778b03e0":
                        raise ValueError("The shared frozen backbone changed")
                    if value["dataset_manifest_sha256"]!=digest(run/"data/manifest.json"):
                        raise ValueError("A training run used another dataset")
                gradient=pair["C"]["alignment_student_gradient"]
                if not math.isfinite(gradient) or gradient<=0:
                    raise ValueError("The teacher loss did not reach the student")
                hashes={group:digest(run/f"seed{seed}/train-{group}/adapters_0500.npz") for group in "BC"}
                training[str(seed)]={"reports":pair,"adapter_sha256":hashes}
            result={"passed":True,"training":training}
            if args.mode=="training":
                filename=f"seed{args.seed}/training-controls.json"
            else:
                groups={"A":baseline}
                for seed in seeds:
                    locked=read(run/f"seed{seed}/training-controls.json")
                    if training[str(seed)]["adapter_sha256"]!=locked["training"][str(seed)]["adapter_sha256"]:
                        raise ValueError("A checkpoint changed during evaluation")
                    for group in "BC":
                        rows=records(run/f"seed{seed}/eval-{group}",cases)
                        for key,row in rows.items():
                            if row["policy_seed"]!=baseline[key]["policy_seed"]:
                                raise ValueError("The per-episode policy seed differs")
                        groups[f"{group}{seed}"]=rows
                tables={}
                for task in (*TASKS,"all"):
                    keys=[key for key in cases if task=="all" or key[0]==task]
                    counts={label:sum(rows[key]["success"] for key in keys) for label,rows in groups.items()}
                    paired={}
                    for seed in seeds:
                        before,after=groups[f"B{seed}"],groups[f"C{seed}"]
                        gains=[key for key in keys if not before[key]["success"] and after[key]["success"]]
                        losses=[key for key in keys if before[key]["success"] and not after[key]["success"]]
                        paired[f"C{seed}-B{seed}"]={"gains":gains,"losses":losses,"difference_percentage_points":100*(len(gains)-len(losses))/len(keys)}
                    tables[task]={"episodes_per_condition":len(keys),"successes":counts,"paired_comparisons":paired}
                result.update(evaluation_controls_passed=True,by_task=tables,identical_initial_rgb_cases=20)
                filename="comparison.json"
    (run/filename).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({key:value for key,value in result.items() if key!="training"}),flush=True)


if __name__=="__main__":
    main()
