"""Summarize matched runs with the seed as the unit of resampling."""

import csv
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.simulation.mixed import BASE, CLASSES, FOLLOW, MIXES, V2
from benchmarks.simulation.sweep import write

ROOT = Path("experiments")
SCENARIOS = list(product(MIXES, (1, 4), (64, 192)))
MEASURES = (
    "goodput",
    "worst",
    "ttft95",
    "ttfat95",
    "wait10",
    "preemptions",
    "recomputed",
    "miss_tpot",
    "failed",
    *map(str, CLASSES),
)


def load(path, seeds, policies):
    groups = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (
                row["policy"],
                int(row["seed"]),
                row["mix"],
                int(row["rate"]),
                int(row["blocks"]),
                row["group"],
            )
            if key in groups:
                raise ValueError("Duplicate key")
            groups[key] = row
    if len(groups) != len(policies) * len(seeds) * len(SCENARIOS) * 4:
        raise ValueError("Unexpected row count")

    def get(p, s, c, k):
        group, field = (k, "attainment") if k in CLASSES else ("all", k)
        return float(groups[p, s, *c, group][field])

    return {
        p: np.array([[[get(p, s, c, k) for k in MEASURES] for c in SCENARIOS] for s in seeds])
        for p in policies
    }


def interval(paired):
    # Enumerate every ordered n-out-of-n resample for five seeds.
    n = len(paired)
    means = paired[np.array(list(product(range(n), repeat=n)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5], axis=0)


def main():
    estimates = []
    scenarios = []
    for study, seeds, policies in [
        ("mixed", range(301, 306), BASE),
        ("mixed_follow", range(401, 406), FOLLOW),
    ]:
        data = load(ROOT / f"{study}.csv", seeds, policies)
        for p, arr in data.items():
            for (mix, rate, blocks), values in zip(SCENARIOS, arr.mean(axis=0), strict=True):
                scenarios.append(
                    dict(
                        study=study,
                        policy=p,
                        mix=mix,
                        rate=rate,
                        blocks=blocks,
                        **dict(zip(MEASURES, values, strict=True)),
                    )
                )
            if p == V2:
                continue
            a, b = (V2, p) if study == "mixed" else (p, V2)
            diff = (data[a] - data[b]).mean(axis=1)
            lo, hi = interval(diff)
            for i, k in enumerate(MEASURES):
                estimates.append(
                    dict(
                        study=study,
                        left=a,
                        right=b,
                        metric=k,
                        delta=diff[:, i].mean(),
                        low=lo[i],
                        high=hi[i],
                    )
                )
    write(ROOT / "mixed_pairs.csv", estimates)
    write(ROOT / "mixed_scenarios.csv", scenarios)
    plot(scenarios)


def plot(rows):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), layout="constrained", sharey=True)
    for ax, study, a, b, title in zip(
        axes,
        ("mixed", "mixed_follow"),
        (V2, "adaptive_v3"),
        ("fcfs", V2),
        ("Adaptive v2 vs FCFS", "Adaptive v3 vs v2"),
        strict=True,
    ):

        def scores(policy, study=study):
            return np.array(
                [
                    [r[str(k)] for k in CLASSES]
                    for r in rows
                    if r["study"] == study and r["policy"] == policy
                ]
            )

        diff = 100 * (scores(a) - scores(b))
        image = ax.imshow(diff, aspect="auto", cmap="BrBG", norm=TwoSlopeNorm(0, -100, 100))
        for (i, j), v in np.ndenumerate(diff):
            ax.text(
                j,
                i,
                f"{v:+.1f}" if abs(v) > 0.05 else "0",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(v) > 52 else "#172439",
            )
        ax.set_xticks(range(3), ["Interactive", "Document", "Reasoning"])
        ax.set_yticks(
            range(20),
            [f"{m.replace('_', ' ')}   ·   {r}/s   ·   {b} blocks" for m, r, b in SCENARIOS],
            fontsize=8,
        )
        ax.tick_params(length=0)
        ax.set_title(title)
        for i in (3.5, 7.5, 11.5, 15.5):
            ax.axhline(i, color="#64748b", lw=0.6)
    fig.colorbar(image, ax=axes, label="Change in deadline attainment (percentage points)")
    fig.suptitle("Simulated deadline attainment by class   /   five paired seeds per panel")
    fig.savefig(ROOT / "mixed.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
