"""Plot the fixed diagnostics and shared-path low-weight validation results."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[2]/"tmp/matplotlib-robotwin"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics",type=Path,required=True)
    parser.add_argument("--validation",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    comparison = json.loads((args.validation/"comparison.json").read_text())["conditions"]
    grid = json.loads((args.diagnostics/"patch-grid-probe.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes = plt.subplots(2,2,figsize=(13,9))
    for seed,color in ((42,"#2872b5"),(43,"#119a8b")):
        rows = [json.loads(x) for x in (args.diagnostics/f"seed{seed}/gradients/records.jsonl").read_text().splitlines()]
        for task,marker,title in (("stack_blocks_three","o","stack"),("blocks_ranking_size","^","size")):
            selected = [r for r in rows if r["state"] == "C500" and r["view"] == "all" and r["task"] == task]
            axes[0,0].scatter([r["weighted_alignment_to_action_norm_0_1"] for r in selected],
                              [r["gradient_cosine"] for r in selected],s=58,color=color,marker=marker,
                              edgecolors="white",linewidths=0.5,label=f"{seed}: {title}")
    axes[0,0].axhline(0,color="#64748b",linewidth=1,linestyle="--")
    axes[0,0].axvline(1,color="#64748b",linewidth=1,linestyle=":")
    axes[0,0].set(title="Existing C500: action vs alignment gradients",xlabel="Weighted alignment / action norm (lambda=0.1)",
                  ylabel="Gradient cosine",xscale="log")
    axes[0,0].legend(fontsize=8,ncol=2)
    x = np.arange(16)
    axes[0,1].plot(x,grid["x_offsets_source_pixels"],marker="o",markersize=4,color="#b96322",label="Current: align_corners=True")
    axes[0,1].plot(x,np.zeros(16),color="#119a8b",linestyle="--",label="Pixel-center mapping: align_corners=False")
    axes[0,1].set(title="Teacher-to-student patch-center mapping",xlabel="Student patch column",ylabel="Offset in source-image pixels",xticks=[0,3,6,9,12,15])
    axes[0,1].legend(fontsize=8)
    labels = ["B","C_0_1","C_0_01"]
    colors = ["#2872b5","#9c7588","#119a8b"]
    width = 0.23
    for index,(label,color) in enumerate(zip(labels,colors,strict=True)):
        values = [comparison[str(seed)][label]["action_loss"]*1000 for seed in (42,43)]
        positions = np.arange(2)+(index-1)*width
        bars = axes[1,0].bar(positions,values,width,color=color,label=label.replace("_0_1"," lambda=0.1").replace("_0_01"," lambda=0.01"))
        for bar,value in zip(bars,values,strict=True):
            axes[1,0].text(bar.get_x()+bar.get_width()/2,value+0.015,f"{value:.3f}",ha="center",fontsize=9)
    axes[1,0].set(title="Shared-path action validation (lower is better)",xticks=[0,1],xticklabels=["Seed 42","Seed 43"],ylabel="Mean action loss x 1,000")
    axes[1,0].set_ylim(0,1.28*max(v["action_loss"]*1000 for seed in comparison.values() for v in seed.values()))
    axes[1,0].legend(fontsize=8)
    positions = np.arange(4)
    ticklabels = []
    per_condition = {"C_0_1":[],"C_0_01":[]}
    for seed in (42,43):
        for task,title in (("stack_blocks_three","stack"),("blocks_ranking_size","size")):
            ticklabels.append(f"{seed}: {title}")
            baseline = comparison[str(seed)]["B"]["by_task"][task]
            for condition in per_condition:
                per_condition[condition].append(100*(comparison[str(seed)][condition]["by_task"][task]/baseline-1))
    for offset,(condition,color,label) in enumerate((("C_0_1","#9c7588","C lambda=0.1"),("C_0_01","#119a8b","C lambda=0.01"))):
        axes[1,1].bar(positions+(offset-0.5)*0.34,per_condition[condition],0.34,color=color,label=label)
    axes[1,1].axhline(0,color="#64748b",linewidth=1)
    axes[1,1].set(title="Validation action loss relative to B",xticks=positions,xticklabels=ticklabels,ylabel="Change from B (%)")
    axes[1,1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(axis="y",alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle("RoboTwin alignment diagnosis and a single lower-weight test",fontsize=16,fontweight="bold")
    fig.text(0.5,0.018,"Diagnostics: 8 fixed validation trajectories. Validation: 40 anchors from 20 trajectories per checkpoint.\nNo new simulation episodes. Validation loss does not establish closed-loop success gains; the grid alternative is not applied to these models.",ha="center",fontsize=9,color="#475569")
    fig.tight_layout(rect=(0,0.075,1,0.95))
    args.output.mkdir(parents=True,exist_ok=True)
    for suffix in ("png","svg"):
        fig.savefig(args.output/f"alignment-diagnostics.{suffix}",dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
