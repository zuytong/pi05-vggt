"""Audit both completed fifty-case evaluations without duplicating shared states."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from analyze_all_results import compare
from analyze_seed43_scale import check_condition, digest, lines, read


TASKS = ("stack_blocks_three", "blocks_ranking_size")
PARTITIONS = ("all_fifty_cases_per_task", "prior_ten_cases_per_task", "additional_forty_cases_per_task")


def summarize(before, after, keys, seed):
    rng = np.random.default_rng(seed)
    output = {}
    for task in (*TASKS, "all"):
        selected = sorted(k for k in keys if task == "all" or k[0] == task)
        counts = {"B":sum(before[k]["success"] for k in selected), "C_0_01":sum(after[k]["success"] for k in selected)}
        paired = compare(before,after,selected)
        samples = np.zeros(50000)
        for name in (TASKS if task == "all" else (task,)):
            subset = [k for k in selected if k[0] == name]
            effect = np.asarray([int(after[k]["success"])-int(before[k]["success"]) for k in subset])
            samples += effect[rng.integers(0,len(subset),size=(len(samples),len(subset)))].sum(axis=1)/len(selected)*100
        output[task] = {"episodes_per_condition":len(selected),"successes":counts,
                        "success_rate_percent":{k:100*v/len(selected) for k,v in counts.items()},
                        "C_minus_B":paired,"paired_case_bootstrap_95_percent_interval_pp":np.quantile(samples,[.025,.975]).tolist()}
    return output


def pool(groups, keys, seed):
    rng = np.random.default_rng(seed)
    output = {}
    for task in (*TASKS,"all"):
        selected = sorted(k for k in keys if task == "all" or k[0] == task)
        counts = {method:sum(rows[method][k]["success"] for rows in groups.values() for k in selected) for method in ("B","C_0_01")}
        samples = np.zeros(50000)
        for name in (TASKS if task == "all" else (task,)):
            subset = [k for k in selected if k[0] == name]
            effect = np.asarray([sum(int(rows["C_0_01"][k]["success"])-int(rows["B"][k]["success"]) for rows in groups.values())/2 for k in subset])
            samples += effect[rng.integers(0,len(subset),size=(len(samples),len(subset)))].sum(axis=1)/len(selected)*100
        changes = {k:tuple(int(groups[s]["C_0_01"][k]["success"])-int(groups[s]["B"][k]["success"]) for s in (42,43)) for k in selected}
        output[task] = {"episodes_per_method":2*len(selected),"unique_initial_states":len(selected),"successes":counts,
                        "success_rate_percent":{k:100*v/(2*len(selected)) for k,v in counts.items()},
                        "mean_C_minus_B_pp":100*(counts["C_0_01"]-counts["B"])/(2*len(selected)),
                        "paired_case_bootstrap_95_percent_interval_pp":np.quantile(samples,[.025,.975]).tolist(),
                        "gains_in_both_training_seeds":[list(k) for k,v in changes.items() if v==(1,1)],
                        "losses_in_both_training_seeds":[list(k) for k,v in changes.items() if v==(-1,-1)],
                        "opposite_changes_across_training_seeds":[list(k) for k,v in changes.items() if v[0]*v[1]<0],
                        "scope":"Task-stratified paired-case uncertainty conditional on the two observed checkpoints per method"}
    return output


def render(run, analysis):
    os.environ.setdefault("MPLCONFIGDIR",str(run.parents[3]/"tmp/matplotlib-robotwin"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes = plt.subplots(2,3,figsize=(12,8))
    colors = ("#2872b5","#119a8b")
    labels = ("B42","C42 .01","B43","C43 .01")
    for ax,task,title in zip(axes[0],(*TASKS,"all"),("Three blocks","Size ranking","Both tasks")):
        for index,(seed,method) in enumerate(((42,"B"),(42,"C_0_01"),(43,"B"),(43,"C_0_01"))):
            table = analysis["by_training_seed"][str(seed)][PARTITIONS[0]][task]
            rate = table["success_rate_percent"][method]
            ax.bar(index,rate,color=colors[index%2],hatch="///" if seed==43 else "",edgecolor="white")
            ax.text(index,rate+2,f"{table['successes'][method]}/{table['episodes_per_condition']}",ha="center",fontsize=9,fontweight="bold")
        ax.set(title=title,ylim=(0,108),xticks=range(4),xticklabels=labels,ylabel="Success rate (%)")
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis="y",alpha=.15)
        ax.set_axisbelow(True)
    ax=axes[1,0]
    pooled=analysis["pooled"][PARTITIONS[0]]
    for x,task in enumerate((*TASKS,"all")):
        for i,method in enumerate(("B","C_0_01")):
            value=pooled[task]
            ax.bar(x+(i-.5)*.35,value["success_rate_percent"][method],width=.35,color=colors[i],label=("B","C .01")[i] if x==0 else None)
    ax.set(title="Mean across the two training seeds",xticks=range(3),xticklabels=("Stack","Rank","All"),ylim=(0,100),ylabel="Success rate (%)")
    ax.legend()
    ax.grid(axis="y",alpha=.15)
    ax.set_axisbelow(True)
    for ax,partition,title in zip(axes[1,1:],(PARTITIONS[0],PARTITIONS[2]),("Paired C - B: all 100 states","Paired C - B: additional 80 states")):
        for y,task in enumerate((*TASKS,"all")):
            value=analysis["pooled"][partition][task]
            point=value["mean_C_minus_B_pp"]
            low,high=value["paired_case_bootstrap_95_percent_interval_pp"]
            ax.errorbar(point,y,xerr=[[point-low],[high-point]],fmt="o",capsize=4,color="#334155")
            ax.text(high+.5,y,f"{point:+g}",va="center",fontsize=9)
        ax.axvline(0,color="#94a3b8",linestyle="--",linewidth=1)
        ax.set(title=title,yticks=range(3),yticklabels=("Stack","Rank","All"),ylim=(2.5,-.5),xlabel="Difference (percentage points)")
        ax.grid(axis="x",alpha=.15)
    fig.suptitle("RoboTwin | paired 50-case evaluation | training seeds 42 and 43",fontsize=15,fontweight="bold")
    fig.text(.5,.012,"Both seeds share 100 initial states. C uses alignment weight 0.01; 500 training updates; policy seed 0.\nError bars resample paired initial states and keep both training seeds together. They do not estimate training-population uncertainty.",ha="center",fontsize=9,color="#475569")
    fig.tight_layout(rect=(0,.07,1,.95),h_pad=2.3,w_pad=2.2)
    for ext in ("png","svg"):
        fig.savefig(run/f"two-seed-success-rates.{ext}",dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    run=args.run.resolve()
    locations={42:run,43:run.parent/"spatial_seed43_scale_v1"}
    if int((run/"run.exit").read_text())!=0 or not read(run/"server-final-verification.json")["passed"]:
        raise ValueError("The seed-42 experiment has not passed final verification")
    cases_list=read(run/"cases/cases.json")["cases"]
    cases={(c["task"],c["environment_seed"]):c for c in cases_list}
    if len(cases)!=100 or any(sum(k[0]==task for k in cases)!=50 for task in TASKS):
        raise ValueError("Unexpected shared case counts")
    freeze=read(run/"case-freeze.json")
    if digest(run/"cases/cases.json")!=freeze["case_file_sha256"] or hashlib.sha256(json.dumps(cases_list,sort_keys=True).encode()).hexdigest()!=freeze["case_catalog_sha256"]:
        raise ValueError("The frozen case catalog changed")
    if digest(locations[43]/"cases/cases.json")!=digest(run/"cases/cases.json"):
        raise ValueError("The training seeds did not use the same case bytes")
    groups,audits,directories={},{},{}
    for seed,parent in locations.items():
        if int((parent/"run.exit").read_text())!=0:
            raise ValueError("A training-seed evaluation is incomplete")
        for name,expected in read(parent/"tools/source-sha256.json").items():
            if digest(parent/"tools"/name)!=expected:
                raise ValueError("A frozen runtime source changed")
        registry=read(parent/"inputs/models.json")["conditions"]
        groups[seed],audits[seed],directories[seed]={},{},{}
        for label,method in ((f"B{seed}","B"),(f"C_0_01_{seed}","C_0_01")):
            model=next(m for m in registry if m["label"]==label)
            directory=parent/model["directory"]
            groups[seed][method],audits[seed][method]=check_condition(directory,cases)
            directories[seed][method]=directory
            original=run.parent/"spatial_fresh_v1"/(f"eval-B{seed}" if method=="B" else f"eval-C01-{seed}")
            rows=lines(original/"episodes.jsonl")
            if lines(directory/"episodes.jsonl")[:20]!=rows:
                raise ValueError("A reused record prefix changed")
            for row in rows:
                for field in ("video","state_trace"):
                    if digest(directory/row[field])!=digest(original/row[field]):
                        raise ValueError("A reused artifact changed")
    for name in ("task_runtime.py","model_runtime.py","serve_robotwin.py","evaluate_robotwin.py","runtime_env.sh"):
        if digest(run/"tools"/name)!=digest(locations[43]/"tools"/name):
            raise ValueError("A rollout component differs between training seeds")
    keysets=(sorted(cases),sorted(k for k in cases if cases[k]["case_index"]<10),sorted(k for k in cases if cases[k]["case_index"]>=10))
    by_seed={str(s):{name:summarize(groups[s]["B"],groups[s]["C_0_01"],keys,20261125+s+i) for i,(name,keys) in enumerate(zip(PARTITIONS,keysets))} for s in (42,43)}
    pooled={name:pool(groups,keys,20261125+i) for i,(name,keys) in enumerate(zip(PARTITIONS,keysets))}
    server=read(run/"comparison.json")
    if not server["passed"] or server["episodes"]!=200:
        raise ValueError("The server comparison did not pass")
    for partition in PARTITIONS:
        for task in (*TASKS,"all"):
            table=by_seed["42"][partition][task]
            saved=server["partitions"][partition][task]
            if table["successes"]!={"B":saved["successes"]["B42"],"C_0_01":saved["successes"]["C_0_01_42"]} or table["C_minus_B"]!=saved["C_minus_B"]:
                raise ValueError("Independent seed-42 results disagree with the server")
    for task in (*TASKS,"all"):
        saved=server["combined_training_seeds"][task]
        actual=pooled[PARTITIONS[0]][task]
        for field in ("successes","unique_initial_states","mean_C_minus_B_pp","paired_case_bootstrap_95_percent_interval_pp"):
            if actual[field]!=saved[field]:
                raise ValueError("Independent shared-case aggregation disagrees with the server")
    failures=[]
    for seed in (42,43):
        for method,rows in groups[seed].items():
            for key,row in sorted(rows.items()):
                if not row["success"]:
                    failures.append({"training_seed":seed,"method":method,"task":key[0],"environment_seed":key[1],**audits[seed][method][key]})
    failure_summary={}
    for seed in (42,43):
        for method in ("B","C_0_01"):
            selected=[r for r in failures if r["training_seed"]==seed and r["method"]==method]
            failure_summary[f"{method}_{seed}"]={"failures":len(selected),"geometry_never_satisfied":sum(r["first_geometry_satisfied_action"] is None for r in selected),
                                                "geometry_ever_satisfied":sum(r["first_geometry_satisfied_action"] is not None for r in selected),
                                                "object_origins_below_0_65m":sum(r["first_object_origin_below_0_65m"] is not None for r in selected),
                                                "final_failed_checks":dict(Counter(k for r in selected for k in r["final_failed_checks"]))}
    inventory={}
    for seed in (42,43):
        for directory in directories[seed].values():
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.suffix in (".jsonl",".mp4"):
                    inventory[str(path)]={"bytes":path.stat().st_size,"sha256":digest(path)}
    result={"passed":True,"analyzed_at":datetime.now().astimezone().isoformat(),"training_seeds":[42,43],"alignment_weight":.01,
            "seed42_primary_records":200,"new_seed42_records":160,"paired_B_C_records":400,"unique_initial_states":100,
            "global_distinct_primary_records":740,"global_unique_initial_states":140,"technical_errors":0,
            "by_training_seed":by_seed,"pooled":pooled,"failure_summary":failure_summary,"failures":failures,"input_artifacts":inventory}
    (run/"two-seed-analysis.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    text=["# Paired B/C videos across two training seeds","","C uses alignment weight 0.01. The four columns share the same initial state and policy seed.","",
          "| Task | Seed | Partition | B42 | C42 | B43 | C43 |","|---|---:|---|---|---|---|---|"]
    for key in sorted(cases):
        cells=[]
        for seed,method in ((42,"B"),(42,"C_0_01"),(43,"B"),(43,"C_0_01")):
            row=groups[seed][method][key]
            path=os.path.relpath(directories[seed][method]/row["video"],run).replace("\\","/")
            cells.append(f"[{'success' if row['success'] else 'failure'}; {row['steps']} actions]({path})")
        text.append(f"| {key[0]} | {key[1]} | {'additional' if cases[key]['case_index']>=10 else 'prior'} | "+" | ".join(cells)+" |")
    (run/"two-seed-case-tables.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    render(run,result)
    print(json.dumps({"passed":True,"paired_records":400,"unique_states":100,"pooled":pooled[PARTITIONS[0]],"failure_summary":failure_summary}))


if __name__=="__main__":
    main()
