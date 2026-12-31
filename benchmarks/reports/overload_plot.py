"""Render the latency sensitivity chart using the aggregated matched trials."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from benchmarks.reports.overload import ASYNC, BASE, BUDGETS

SERIES = {
    BASE: ("Stock vLLM", "#33559e", "o"),
    ASYNC: ("Original v4", "#ac5a22", "s"),
    "deadline": ("Deadline-aware v4", "#007562", "D"),
}


def main():
    with Path("experiments/overload_summary.csv").open() as f:
        data = {
            (r["policy"], int(r["rate"])): r
            for r in csv.DictReader(f)
            if r["workload"] == "sustained"
        }
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.23, top=0.71, wspace=0.12)
    fig.text(
        0.065,
        0.905,
        "How many timely answers also start fast enough?",
        fontsize=19,
        weight="bold",
        color="#102a43",
    )
    fig.text(
        0.066,
        0.835,
        "T4  /  Qwen3-0.6B     •     Mean answers per second across three 72-second windows at each rate",
        fontsize=11,
        color="#466078",
    )
    for ax, rate in zip(axes, (4, 5, 6), strict=True):
        ax.set_title(
            f"{rate} requests/s offered", loc="left", weight="bold", fontsize=12, color="#102a43"
        )
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce6ef")
        ax.set_axisbelow(True)
        ax.set_ylim(0, 6.3)
        ax.set_yticks(range(7))
        ax.set_xticks(range(5), ["300", "500", "750", "1,000", "Class\nonly"])
        ax.tick_params(length=0, pad=6, labelcolor="#38536b")
        for policy, (_, color, marker) in SERIES.items():
            row = data[policy, rate]
            y = [float(row[f"within_{b}"]) for b in BUDGETS] + [float(row["goodput"])]
            ax.plot(
                range(5),
                y,
                color=color,
                lw=2.1,
                marker=marker,
                markersize=7,
                markerfacecolor="white",
                markeredgewidth=1.8,
            )
    fig.text(0.067, 0.084, "Extra first-token limit per request (ms)", fontsize=10, color="#38536b")
    fig.legend(
        handles=[
            Line2D([0], [0], label=label, color=color, marker=marker)
            for label, color, marker in SERIES.values()
        ],
        loc="lower right",
        bbox_to_anchor=(0.98, 0.059),
        frameon=False,
        ncol=3,
    )
    fig.savefig("docs/overload.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
