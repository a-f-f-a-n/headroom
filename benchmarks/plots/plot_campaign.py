"""Render development rates separately from paired evaluation estimates."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    groups = [
        json.loads(Path(f"results/gpu_{part}/report.json").read_text())
        for part in ("boundary", "primary")
    ]
    fig, (sweep, delta) = plt.subplots(
        1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    ink = "#142942"
    fig.subplots_adjust(left=0.08, right=0.96, wspace=0.36, bottom=0.24, top=0.72)
    fig.text(
        0.08, 0.90, "Headroom   /   Qwen3-0.6B on Tesla T4", color=ink, weight="bold", fontsize=19
    )
    fig.text(
        0.08,
        0.83,
        "960 MiB KV cache     •     Greedy decoding     •     Combined latency deadlines",
        color="#476480",
        fontsize=11,
    )
    for ax in (sweep, delta):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, pad=7)
        ax.set_axisbelow(True)
    rates = [2, 4, 6, 8, 24, 48]
    for name, label, color, marker in [
        ("fcfs", "Stock FCFS", "#2358ab", "o"),
        ("headroom_adaptive_v2", "Adaptive v2", "#c54616", "s"),
    ]:
        values = {
            int(k.split("-")[0][4:]): 100 * r["slo_passes"] / r["n"]
            for group in groups
            for k, r in group["runs"].items()
            if k.startswith("rate") and r["policy"] == name
        }
        sweep.plot(
            range(len(rates)),
            [values[x] for x in rates],
            color=color,
            lw=2.5,
            marker=marker,
            ms=6,
            label=label,
        )
    sweep.set_xticks(range(len(rates)), rates)
    sweep.set_ylim(-4, 107)
    sweep.grid(axis="y", color="#e2eaf1")
    sweep.axhline(90, color="#6f8191", ls="--", lw=1)
    sweep.text(5, 93, "90% target", ha="right", fontsize=9, color="#52697e")
    sweep.set_title(
        "Station lookups   /   deadlines met (%)", loc="left", pad=14, weight="bold", color=ink
    )
    sweep.set_xlabel("Offered requests/s   ·   64 requests per point", labelpad=10)
    sweep.legend(loc="center left", frameon=False, fontsize=9)
    delta.set_title(
        "Parcel lookups   /   goodput change", loc="left", pad=14, weight="bold", color=ink
    )
    delta.axvline(0, color=ink, lw=1, ls="--")
    delta.grid(axis="x", color="#e2eaf1")
    for i, g in enumerate(groups):
        x = g["heldout_adaptive_minus_stock"]["goodput"]
        delta.scatter(x["deltas"], i + np.linspace(-0.1, 0.1, 5), color="#809cb7", s=26)
        delta.hlines(i + 0.2, *x["ci95"], color="#087466", lw=3)
        delta.scatter(x["mean"], i + 0.2, color="#087466", marker="D", s=48)
        delta.text(
            x["mean"], i + 0.34, f"{x['mean']:+.3f}", ha="center", color="#087466", weight="bold"
        )
    delta.set_ylim(-0.28, 1.51)
    delta.set_yticks([0, 1], ["6 RPS", "24 RPS"])
    delta.set_xlabel("Adaptive minus stock   ·   answers/s", labelpad=10)
    fig.text(
        0.08,
        0.055,
        "Left  /  One development seed, rates shown categorically.      Right  /  Five paired seeds per rate, mean and 95% bootstrap interval.",
        fontsize=9,
        color=ink,
    )
    fig.savefig("docs/t4_campaign.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
