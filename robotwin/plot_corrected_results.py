"""Plot paired corrected-cache outcomes without treating repeated seeds as new states."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run.resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(root.parents[3] / "tmp/matplotlib-robotwin"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    value = json.loads((root / "corrected-analysis.json").read_text(encoding="utf-8"))
    tasks = ("stack_blocks_three", "blocks_ranking_size", "all")
    methods = ("B", "old_C", "corrected_C")
    colors = ("#2872b5", "#df9026", "#119a8b")
    labels = ("B", "Old C: True", "Corrected C: False")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ax = axes[0, 0]
    for i, (seed, method) in enumerate((s, m) for s in (42, 43) for m in methods):
        table = value["by_training_seed"][str(seed)]["all"]
        count = table["successes"][method]
        ax.bar(i, count, color=colors[methods.index(method)], hatch="///" if seed == 43 else None, edgecolor="white")
        ax.text(i, count + 1.5, f"{count}/100", ha="center", fontsize=9, fontweight="bold")
    ax.axvline(2.5, color="#94a3b8", linewidth=.8, linestyle="--")
    ax.set(title="Total success by training seed", xticks=range(6),
           xticklabels=("B42", "Old C42", "New C42", "B43", "Old C43", "New C43"),
           ylabel="Success rate (%)", ylim=(0, 105))
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)

    ax = axes[0, 1]
    for x, task in enumerate(tasks):
        for i, method in enumerate(methods):
            count = sum(value["by_training_seed"][str(s)][task]["successes"][method] for s in (42, 43))
            n = 200 if task == "all" else 100
            rate = 100 * count / n
            position = x + (i - 1) * .25
            ax.bar(position, rate, width=.24, color=colors[i], label=labels[i] if x == 0 else None)
            ax.text(position, rate + 1.3, f"{count}/{n}", ha="center", fontsize=8, rotation=30)
    ax.set(title="Combined counts across two training seeds", xticks=range(3), xticklabels=("Stack", "Rank", "All"),
           ylabel="Success rate (%)", ylim=(0, 108))
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)

    ax = axes[1, 0]
    for i, reference in enumerate(("B", "old_C")):
        for y, task in enumerate(tasks):
            row = value["pooled"]["all_100_states"][f"corrected_C_minus_{reference}"][task]
            point = row["mean_C_minus_B_pp"]
            low, high = row["paired_case_bootstrap_95_percent_interval_pp"]
            ax.errorbar(point, y + (i - .5) * .25, xerr=[[point - low], [high - point]], fmt="o",
                        capsize=4, color=(colors[0], colors[1])[i], label=("New C - B", "New C - old C")[i] if y == 0 else None)
    ax.axvline(0, color="#94a3b8", linestyle="--")
    ax.set(title="Paired-case 95% intervals", yticks=range(3), yticklabels=("Stack", "Rank", "All"),
           xlabel="Success-rate difference (percentage points)", ylim=(2.5, -.7), xlim=(-13, 18))
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="x", alpha=.15)

    ax = axes[1, 1]
    changes = np.asarray([[100 * (value["by_training_seed"][str(s)][task]["successes"]["corrected_C"] -
                                   value["by_training_seed"][str(s)][task]["successes"]["old_C"]) /
                           value["by_training_seed"][str(s)][task]["episodes_per_condition"] for task in tasks] for s in (42, 43)])
    im = ax.imshow(changes, cmap="RdYlGn", vmin=-10, vmax=10, aspect="auto")
    for y in range(2):
        for x in range(3):
            ax.text(x, y, f"{changes[y, x]:+g} pp", ha="center", va="center", fontsize=15, fontweight="bold")
    ax.set(title="Sampling change only: new C minus old C", xticks=range(3), xticklabels=("Stack", "Rank", "All"),
           yticks=range(2), yticklabels=("Seed 42", "Seed 43"))
    fig.colorbar(im, ax=ax, shrink=.8, label="Percentage points")

    fig.suptitle("RoboTwin | corrected teacher sampling | 50 cases per task", fontsize=17, fontweight="bold")
    fig.text(.5, .013, "C uses lambda=0.01 and 500 updates. True/False denotes align_corners. Both training seeds share 100 initial states.\nIntervals resample paired states within each task and retain both observed seeds; they do not estimate training-population uncertainty.",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .075, 1, .95), h_pad=2.8, w_pad=2.2)
    for ext in ("png", "svg"):
        fig.savefig(root / f"corrected-success-rates.{ext}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
