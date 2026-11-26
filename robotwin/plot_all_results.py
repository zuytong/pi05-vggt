"""Plot the independently recounted RoboTwin outcomes and spatial losses."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[2]/"tmp/matplotlib-robotwin"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"A":"#64748b","B":"#2872b5","C":"#119a8b","D":"#8955b4"}
TITLES = {"pick_dual_bottles":"Dual bottles | 50 updates","stack_bowls_two":"Two bowls | 50 updates",
          "stack_blocks_three":"Three blocks | 500 updates","blocks_ranking_size":"Size ranking | 500 updates"}


def save(fig,path):
    fig.savefig(path.with_suffix(".png"),dpi=180,bbox_inches="tight",facecolor="white")
    fig.savefig(path.with_suffix(".svg"),bbox_inches="tight",facecolor="white")
    plt.close(fig)


def render(output,analysis,training):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes = plt.subplots(2,2,figsize=(12,8))
    for ax,(stage_name,task) in zip(axes.flat,[("clean_50",t) for t in TITLES if "blocks" not in t]+[("spatial_500",t) for t in TITLES if "blocks" in t]):
        table = analysis["stages"][stage_name]["tables"][task]
        labels = [x for x in ("A","B42","C42","D42","B43","C43") if x != "D42" or stage_name == "clean_50"]
        for i,label in enumerate(labels):
            if label not in table["successes"]:
                ax.text(i,8,"pending",ha="center",fontsize=9,color="#64748b")
                continue
            n = table["successes"][label]
            ax.bar(i,10*n,width=0.68,color=COLORS[label[0]],hatch="///" if label.endswith("43") else "",edgecolor="white")
            ax.text(i,10*n+2,f"{n}/10",ha="center",fontsize=10,fontweight="bold")
        ax.set(title=TITLES[task],ylim=(0,113),ylabel="Success rate (%)",xticks=range(len(labels)),xticklabels=labels)
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis="y",alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle("RoboTwin matched-case outcomes",fontsize=17,fontweight="bold",y=0.99)
    fig.text(0.5,0.02,"10 fixed cases per task; policy seed 0. Training seeds 42 and 43 share initial states.\nTasks and training budgets differ between rows. A is evaluated once in each setting.",ha="center",fontsize=10,color="#475569")
    fig.tight_layout(rect=(0,0.075,1,0.95))
    save(fig,output/"success-rates")
    fig,axes = plt.subplots(2,2,figsize=(12,7))
    for row,seed in enumerate((42,43)):
        for group in "BC":
            records = training["spatial_500"][f"{group}{seed}"]["updates"]
            actions = np.asarray([r["action_loss"] for r in records])
            smooth = np.convolve(actions,np.ones(20)/20,mode="valid")
            axes[row,0].plot(np.arange(20,len(records)+1),smooth,label=group,color=COLORS[group],linewidth=1.5)
        c = training["spatial_500"][f"C{seed}"]
        records = c["updates"]
        align = np.asarray([r["alignment_loss"] for r in records])
        axes[row,1].plot(np.arange(1,len(records)+1),align,color=COLORS["C"],linewidth=1.2)
        bval = training["spatial_500"][f"B{seed}"]["verification"]["validation_action_loss"]
        cval = c["verification"]["validation_action_loss"]
        axes[row,0].set(title=f"Seed {seed}: action loss (20-update mean)",xlabel="Update",ylabel="Training action loss",yscale="log")
        axes[row,0].legend(title=f"Final validation: B={bval:.6f}, C={cval:.6f}",fontsize=9,title_fontsize=9)
        axes[row,1].set(title=f"Seed {seed}: C alignment objective",xlabel="Update",ylabel="Unweighted alignment loss")
        axes[row,1].set_ylim(bottom=0)
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    fig.suptitle("Teacher alignment improves while action validation favors B",fontsize=15,fontweight="bold")
    fig.text(0.5,0.01,"Loss curves support diagnosis; they do not replace closed-loop success rates. Loss scales do not measure gradient competition.",ha="center",fontsize=9,color="#475569")
    fig.tight_layout(rect=(0,0.04,1,0.94))
    save(fig,output/"spatial-training-losses")
