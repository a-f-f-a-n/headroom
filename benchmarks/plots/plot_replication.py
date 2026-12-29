"""Produce the paper's independent-replication figure from the ten seed blocks."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from benchmarks.reports.mixed_report import MEASURES, ROOT, SCENARIOS, load
from benchmarks.simulation.replication import POLICIES, SEEDS


def main():
    data = load(ROOT / "replication.csv", SEEDS, POLICIES)
    names = ["FCFS", "Nested WAIT", "PASCAL", "Cascade", "Adaptive v2", "Adaptive v3"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1), layout="constrained")
    for ax, metric, title in zip(
        axes,
        ("goodput", "worst"),
        ("On-time answers per second", "Lowest class success rate"),
        strict=True,
    ):
        for j, (blocks, color) in enumerate([(64, "#bd5817"), (192, "#00766c")]):
            mask = [b == blocks for _, _, b in SCENARIOS]
            for i, policy in enumerate(POLICIES):
                vals = data[policy][:, mask, MEASURES.index(metric)].mean(axis=1)
                y = len(names) - 1 - i + (0.13 if j == 0 else -0.13)
                ax.scatter(
                    vals, np.full(len(vals), y), s=12, color=color, alpha=0.27, edgecolors="none"
                )
                ax.scatter(
                    vals.mean(),
                    y,
                    s=50,
                    marker="D",
                    color=color,
                    edgecolors="white",
                    linewidths=0.6,
                    label=f"{blocks} blocks" if i == 0 else None,
                )
        ax.set_yticks(range(len(names)), names[::-1] if metric == "goodput" else [""] * len(names))
        ax.set_title(title, loc="left", fontsize=12, pad=11)
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.margins(x=0.08, y=0.09)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(
        ncols=2, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(1, -0.13)
    )
    fig.savefig(ROOT / "replication.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
