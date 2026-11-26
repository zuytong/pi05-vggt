"""Recount all RoboTwin conditions and audit the recorded spatial predicates."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


BACKBONE = "adc40c9dd231f0fadc112ebc0e5012ca3364808feda6abf3b1c52c2b778b03e0"
PAIR_FIELDS = ("initial_adapter_sha256", "frozen_sha256", "order_sha256", "sample_sequence_sha256", "dataset_manifest_sha256")
TASKS = {
    "clean_50": ("pick_dual_bottles", "stack_bowls_two"),
    "spatial_500": ("stack_blocks_three", "blocks_ranking_size"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    text = path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        raise ValueError(f"Incomplete record: {path}")
    return [json.loads(line) for line in text.splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predicates(task, state):
    a, b, c = state["objects"]
    common = {"left_gripper_open": state["grippers_open"][0], "right_gripper_open": state["grippers_open"][1]}
    if task == "stack_blocks_three":
        return {"lower_xy": abs(b[0]-a[0]) < 0.025 and abs(b[1]-a[1]) < 0.025,
                "lower_height": abs(b[2]-(a[2]+0.05)) < 0.012,
                "upper_xy": abs(c[0]-b[0]) < 0.025 and abs(c[1]-b[1]) < 0.025,
                "upper_height": abs(c[2]-(b[2]+0.05)) < 0.012, **common}
    return {"neighbor_x_spacing": abs(a[0]-b[0]) < 0.13 and abs(b[0]-c[0]) < 0.13,
            "neighbor_y_alignment": abs(a[1]-b[1]) < 0.03 and abs(b[1]-c[1]) < 0.03,
            "x_order": a[0] < b[0] < c[0], **common}


def audit_trace(directory, row):
    trace = read_lines(directory / row["state_trace"])
    if [x["action"] for x in trace] != list(range(1, row["steps"]+1)):
        raise ValueError("A spatial state trace has missing actions")
    states = []
    for state in trace:
        if len(state["objects"]) != 3 or any(len(x) != 3 for x in state["objects"]):
            raise ValueError("A spatial trace has an unexpected object dimension")
        if any(not math.isfinite(x) for obj in state["objects"] for x in obj):
            raise ValueError("A spatial object position is nonfinite")
        if len(state["grippers_open"]) != 2 or any(type(x) is not bool for x in state["grippers_open"]):
            raise ValueError("A spatial trace has invalid gripper states")
        states.append(predicates(row["task"], state))
    full = [i+1 for i, value in enumerate(states) if all(value.values())]
    if bool(full) != row["success"] or (row["success"] and full[-1] != row["steps"]):
        raise ValueError("The reconstructed official predicates contradict the episode outcome")
    geometry = [i+1 for i, value in enumerate(states)
                if all(passed for name, passed in value.items() if not name.endswith("gripper_open"))]
    low = [state["action"] for state in trace if any(obj[2] < 0.65 for obj in state["objects"])]
    milestones = {}
    if row["task"] == "stack_blocks_three":
        intervals = []
        start = None
        for index,value in enumerate(states):
            good = value["lower_xy"] and value["lower_height"]
            if good and start is None:
                start = index+1
            if not good and start is not None:
                intervals.append([start,index])
                start = None
        if start is not None:
            intervals.append([start,len(states)])
        released = [i+1 for i,value in enumerate(states) if all(value[k] for k in
                    ("lower_xy","lower_height","left_gripper_open","right_gripper_open"))]
        milestones = {"lower_pair_geometry_intervals":intervals,
                      "lower_pair_both_grippers_open_first_action":released[0] if released else None,
                      "lower_pair_both_grippers_open_last_action":released[-1] if released else None}
    return {"final_checks": states[-1], "final_failed_checks": [name for name, passed in states[-1].items() if not passed],
            "first_geometry_satisfied_action": geometry[0] if geometry else None,
            "geometry_satisfied_actions": len(geometry), "first_object_origin_below_0_65m": low[0] if low else None,
            "final_objects": trace[-1]["objects"], "final_grippers_open": trace[-1]["grippers_open"], **milestones}


def load_condition(directory, cases, spatial):
    rows = read_lines(directory / "episodes.jsonl")
    indexed = {(x["task"], x["environment_seed"]): x for x in rows}
    if len(rows) != 20 or indexed.keys() != cases.keys():
        raise ValueError("Missing, duplicate or unexpected evaluation cases")
    audit = {}
    for key, row in indexed.items():
        case = cases[key]
        if type(row["success"]) is not bool or row["technical_error"] is not None:
            raise ValueError("An evaluation contains a technical error")
        expected_dimension = 35 if spatial else 28
        if len(row["initial_geometry"]) != expected_dimension or len(case["initial_geometry"]) != expected_dimension:
            raise ValueError("An initial geometry dimension changed")
        if any(not math.isfinite(a) or abs(a-b) > 1e-4 for a,b in zip(row["initial_geometry"], case["initial_geometry"])):
            raise ValueError("An initial geometry differs from the frozen case")
        if row["instruction"] != case["instruction"] or row["strategy_seed"] != 0:
            raise ValueError("An instruction or strategy seed changed")
        if spatial and row["initial_rgb_sha256"] != case["initial_rgb_sha256"]:
            raise ValueError("A spatial initial image differs from the expert catalog")
        limit = 1200 if spatial else (400 if key[0] == "pick_dual_bottles" else 900)
        if row["step_limit"] != limit or not 0 < row["steps"] <= limit:
            raise ValueError("An episode action limit changed")
        if row["termination"] != ("success" if row["success"] else "step_limit") or (not row["success"] and row["steps"] != limit):
            raise ValueError("An outcome contradicts its termination")
        if not (directory / row["video"]).is_file():
            raise ValueError("A complete episode has no video")
        if spatial:
            audit[key] = audit_trace(directory, row)
    verified = read(directory / "verification.json")
    if not verified["passed"] or verified["episodes"] != 20 or verified["successes"] != sum(x["success"] for x in rows):
        raise ValueError("An evaluation report disagrees with its raw records")
    return indexed, audit


def compare(before, after, keys):
    gains = [list(key) for key in keys if not before[key]["success"] and after[key]["success"]]
    losses = [list(key) for key in keys if before[key]["success"] and not after[key]["success"]]
    n = len(gains)+len(losses)
    p = min(1.0, 2*sum(math.comb(n,k) for k in range(min(len(gains),len(losses))+1))/2**n)
    return {"gains": gains, "losses": losses, "difference_percentage_points": 100*(len(gains)-len(losses))/len(keys),
            "exact_mcnemar_two_sided_p_exploratory": p}


def inspect_training(paths, steps):
    values = {}
    for label, directory in paths.items():
        verification = read(directory / "verification.json")
        updates = read_lines(directory / "updates.jsonl")
        if not verification["passed"] or not verification["frozen_unchanged"] or verification["frozen_sha256"] != BACKBONE:
            raise ValueError("A training verification failed")
        if verification["steps"] != steps or verification["group"] != label[0] or verification["seed"] != int(label[1:]):
            raise ValueError("A training budget, seed or group changed")
        if [row["step"] for row in updates] != list(range(1,steps+1)):
            raise ValueError("Training updates are incomplete")
        for row in updates:
            if any(not math.isfinite(row[key]) for key in ("action_loss", "alignment_loss", "loss", "adapter_gradient", "adapter_update")):
                raise ValueError("A training update is nonfinite")
        gradient = verification["alignment_student_gradient"]
        if label[0] != "B" and (not math.isfinite(gradient) or gradient <= 0):
            raise ValueError("The auxiliary loss did not reach the student")
        window = min(50,steps)
        values[label] = {"verification": verification, "updates": updates,
                         "first_action_loss": updates[0]["action_loss"], "first_alignment_loss": updates[0]["alignment_loss"],
                         "last50_action_loss": sum(x["action_loss"] for x in updates[-window:])/window,
                         "last50_alignment_loss": sum(x["alignment_loss"] for x in updates[-window:])/window}
    for seed in (42,43):
        a,b = values[f"B{seed}"],values[f"C{seed}"]
        for field in PAIR_FIELDS:
            if a["verification"][field] != b["verification"][field]:
                raise ValueError("The paired training controls differ")
        for x,y in zip(a["updates"],b["updates"]):
            if any(x[k] != y[k] for k in ("step","task","episode","frame")):
                raise ValueError("The B/C training samples differ")
    if values["B42"]["verification"]["initial_adapter_sha256"] == values["B43"]["verification"]["initial_adapter_sha256"]:
        raise ValueError("The independent training seeds reused an initialization")
    if "D42" in values:
        c,d = values["C42"],values["D42"]
        if any(c["verification"][field] != d["verification"][field] for field in (*PAIR_FIELDS,"initial_projector_sha256")):
            raise ValueError("The C/D position comparison was not paired")
        if any(any(a[k] != b[k] for k in ("step","task","episode","frame")) for a,b in zip(c["updates"],d["updates"])):
            raise ValueError("The C/D training samples differ")
    return values


def stage(results, name, pending_allowed):
    spatial = name == "spatial_500"
    base = results / ("spatial_v1" if spatial else "followup_43_v1")
    catalog = read(base / ("cases/cases.json" if spatial else "inputs/cases.json"))
    expected_hash = hashlib.sha256(json.dumps(catalog["cases"],sort_keys=True).encode()).hexdigest()
    if not catalog["passed"] or expected_hash != catalog["case_catalog_sha256"]:
        raise ValueError("The expert case catalog failed its checksum")
    cases = {(x["task"],x["environment_seed"]): x for x in catalog["cases"]}
    if len(cases) != 20 or any(sum(k[0] == task for k in cases) != 10 for task in TASKS[name]):
        raise ValueError("The task case counts differ")
    locations = {"A": base/"eval-A"}
    training_paths = {}
    for seed in (42,43):
        for group in "BC":
            parent = base/f"seed{seed}" if spatial else (results/"pilot_v1" if seed == 42 else base)
            locations[f"{group}{seed}"] = parent/f"eval-{group}"
            training_paths[f"{group}{seed}"] = parent/f"train-{group}"
    if not spatial:
        locations["D42"] = results/"pilot_v1/eval-D"
        training_paths["D42"] = results/"pilot_v1/train-D"
    groups,audits,pending = {},{},[]
    for label,directory in locations.items():
        if not (directory/"verification.json").exists():
            if not pending_allowed:
                raise ValueError(f"The evaluation is still pending: {name} {label}")
            pending.append(label)
            continue
        groups[label],audits[label] = load_condition(directory,cases,spatial)
    for key in cases:
        for field in ("initial_rgb_sha256","policy_seed","strategy_seed","instruction","step_limit"):
            if len({values[key][field] for values in groups.values()}) != 1:
                raise ValueError("A paired evaluation field differs across conditions")
    if not spatial:
        originals = read_lines(results/"pilot_v1/eval-A/episodes.jsonl")
        if len(originals) != 4 or any(groups["A"][(row["task"],row["environment_seed"])] != row for row in originals):
            raise ValueError("The four original A episodes were not preserved")
    training = inspect_training(training_paths,500 if spatial else 50)
    tables = {}
    for task in (*TASKS[name],"all"):
        keys = sorted(k for k in cases if task == "all" or k[0] == task)
        counts = {label:sum(value[k]["success"] for k in keys) for label,value in groups.items()}
        pairs = [("A",label) for label in groups if label != "A"]
        pairs += [(f"B{s}",f"C{s}") for s in (42,43) if f"C{s}" in groups]
        if "D42" in groups:
            pairs += [("C42","D42")]
        tables[task] = {"episodes_per_condition":len(keys),"successes":counts,
                        "success_rate_percent":{label:100*n/len(keys) for label,n in counts.items()},
                        "paired_comparisons":{f"{after}-{before}":compare(groups[before],groups[after],keys) for before,after in pairs}}
    if not pending:
        server = read(base/"comparison.json")
        training_valid = server.get("passed") if spatial else server.get("training_controls_passed")
        if not training_valid or not server.get("evaluation_controls_passed"):
            raise ValueError("The final server comparison failed")
        for task in (*TASKS[name],"all"):
            if tables[task]["successes"] != server["by_task"][task]["successes"]:
                raise ValueError("Independent counts disagree with the server comparison")
        marker = base/("resume.exit" if spatial else "followup.exit")
        if int(marker.read_text()) != 0:
            raise ValueError("The completed experiment has a nonzero final exit")
    cases_out = []
    for key in sorted(cases):
        cases_out.append({"task":key[0],"environment_seed":key[1],"groups":{
            label:{"success":values[key]["success"],"steps":values[key]["steps"],
                   "video":str((locations[label]/values[key]["video"]).relative_to(results)),
                   **({"predicate_audit":audits[label][key]} if spatial else {})}
            for label,values in groups.items()}})
    diagnostics = {}
    if spatial:
        for label,values in audits.items():
            failed = [a for key,a in values.items() if not groups[label][key]["success"]]
            diagnostics[label] = {"failed_episodes":len(failed),
                                  "final_failed_checks":dict(Counter(name for a in failed for name in a["final_failed_checks"])),
                                  "geometry_ever_satisfied_failures":sum(a["geometry_satisfied_actions"]>0 for a in failed),
                                  "object_origin_below_0_65m_failures":sum(a["first_object_origin_below_0_65m"] is not None for a in failed)}
    clean_training = {label:{k:v for k,v in value.items() if k != "updates"} for label,value in training.items()}
    training_diagnostics = {}
    for seed in (42,43):
        b,c = training[f"B{seed}"],training[f"C{seed}"]
        training_diagnostics[str(seed)] = {
            "C_vs_B_validation_action_loss_change_percent":100*(c["verification"]["validation_action_loss"]/b["verification"]["validation_action_loss"]-1),
            "C_vs_B_first_action_loss_change_percent":100*(c["first_action_loss"]/b["first_action_loss"]-1),
            "same_first_sample":all(b["updates"][0][key] == c["updates"][0][key] for key in ("task","episode","frame")),
            "auxiliary_gradient_measurement":"After the first update; the logs do not measure the action/alignment gradient cosine at identical parameters"}
    inputs = [base/("cases/cases.json" if spatial else "inputs/cases.json"),base/"comparison.json"]
    inputs += [directory/"episodes.jsonl" for label,directory in locations.items() if label in groups]
    inputs += [directory/name for directory in training_paths.values() for name in ("verification.json","updates.jsonl")]
    return {"complete":not pending,"pending_conditions":pending,"updates":500 if spatial else 50,
            "unique_initial_states":20,"training_seeds":[42,43],"strategy_seed":0,
            "tables":tables,"training":clean_training,"case_table":cases_out,"predicate_diagnostics":diagnostics,
            "paired_training_diagnostics":training_diagnostics,
            "analysis_input_sha256":{str(p.relative_to(results)):digest(p) for p in inputs if p.exists()}},training


def bootstrap(stage_result):
    import numpy as np
    rng = np.random.default_rng(20261123)
    by_task = {}
    for row in stage_result["case_table"]:
        values = [int(row["groups"][f"C{s}"]["success"])-int(row["groups"][f"B{s}"]["success"]) for s in (42,43)]
        by_task.setdefault(row["task"],[]).append(sum(values)/2)
    samples = sum(np.asarray(values)[rng.integers(0,len(values),size=(20000,len(values)))].sum(axis=1) for values in by_task.values())/20*100
    return {"difference_percentage_points":sum(sum(x) for x in by_task.values())/20*100,
            "paired_case_bootstrap_95_percent_interval":np.quantile(samples,[0.025,0.975]).tolist(),
            "replicates":20000,"sampling":"Stratified by task; the two observed training seeds remain paired inside every resampled initial state",
            "scope":"Conditional on the two trained models; this interval does not estimate variation over a population of training seeds"}


def write_cases(output, analysis):
    text = ["# RoboTwin paired case outcomes", "", "S = success, F = failure. Numbers are executed actions. Each cell links to the original video.", ""]
    for name,result in analysis["stages"].items():
        labels = [label for label in ("A","B42","C42","D42","B43","C43") if label in result["tables"]["all"]["successes"]]
        text += [f"## {name}","","| Task | Environment seed | " + " | ".join(labels) + " |", "|---|---:|" + "---:|"*len(labels)]
        for row in result["case_table"]:
            cells = [f"{row['task']}",str(row["environment_seed"])]
            for label in labels:
                value = row["groups"][label]
                cells.append(f"[{'S' if value['success'] else 'F'} {value['steps']}](../{value['video']})")
            text.append("| " + " | ".join(cells) + " |")
        text.append("")
    text += ["## Spatial failure predicates", "", "Conditions are reconstructed from the recorded object origins and gripper states using the official task tolerances. Multiple failed conditions can coexist.","", "| Condition | Task | Seed | Failed checks at termination | Geometry ever satisfied | Object origin below 0.65 m |", "|---|---|---:|---|---|---|"]
    for row in analysis["stages"]["spatial_500"]["case_table"]:
        for label,value in row["groups"].items():
            if value["success"]:
                continue
            audit = value["predicate_audit"]
            text.append(f"| {label} | {row['task']} | [{row['environment_seed']}](../{value['video']}) | {', '.join(audit['final_failed_checks'])} | {audit['geometry_satisfied_actions'] > 0} | {audit['first_object_origin_below_0_65m'] is not None} |")
    (output/"case-tables.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--allow-pending",action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    stages,training = {},{}
    for name in TASKS:
        stages[name],training[name] = stage(args.results,name,args.allow_pending)
        if stages[name]["complete"]:
            stages[name]["mean_C_minus_B"] = bootstrap(stages[name])
    analysis = {"checked_at":datetime.now().astimezone().isoformat(),"complete":all(s["complete"] for s in stages.values()),
                "stages":stages,"unique_initial_states":40,
                "distinct_model_case_records":sum(len(s["case_table"])*len(s["tables"]["all"]["successes"]) for s in stages.values()),
                "technical_errors":0,"A_not_duplicated_across_training_seeds":True,
                "cross_stage_scope":"Tasks, anchor counts and training updates differ; do not attribute cross-stage changes to update count alone"}
    (args.output/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8")
    write_cases(args.output,analysis)
    import plot_all_results
    plot_all_results.render(args.output,analysis,training)
    print(json.dumps({"complete":analysis["complete"],"records":analysis["distinct_model_case_records"],
                      "stages":{name:{"counts":s["tables"]["all"]["successes"],"pending":s["pending_conditions"],"mean_C_minus_B":s.get("mean_C_minus_B")} for name,s in stages.items()}}))


if __name__ == "__main__":
    main()
