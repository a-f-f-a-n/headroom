"""Build tables and curves only from recorded replay summaries."""

import csv
from pathlib import Path

import numpy as np

from benchmarks.simulation.sweep import POLICIES, RATES, write


def paired(values):
    v = np.asarray(values)
    means = np.random.default_rng(42).choice(v, size=(10000, len(v))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def frontier(points):
    return sorted(
        {
            (x, y)
            for x, y in points
            if not any(a >= x and b <= y and (a > x or b < y) for a, b in points)
        }
    )


def summarize(rows, policies=POLICIES):
    out = []
    for blocks in [192, 384]:
        for policy in policies:
            contiguous = True
            for rate in RATES:

                def select(name, b=blocks, r=rate):
                    return {
                        int(row["window"]): row
                        for row in rows
                        if row["policy"] == name
                        and int(row["blocks"]) == b
                        and float(row["rate"]) == r
                    }

                selected = select(policy)
                base = select("fcfs")
                if set(selected) != set(range(5, 10)) or set(selected) != set(base):
                    raise ValueError("Incomplete pairs")
                delta = [
                    float(row["goodput"]) - float(base[i]["goodput"]) for i, row in selected.items()
                ]
                lo, hi = paired(delta)
                means = {
                    k: float(np.mean([float(x[k]) for x in selected.values()]))
                    for k in (
                        "attainment",
                        "growth",
                        "failures",
                        "goodput",
                        "ttft95",
                        "preemptions",
                        "token_goodput",
                    )
                }
                ok = means["attainment"] >= 0.9 and means["growth"] <= 1 and means["failures"] == 0
                contiguous &= ok
                out.append(
                    dict(
                        blocks=blocks,
                        policy=policy,
                        rate=rate,
                        within_limit=contiguous,
                        passes=ok,
                        delta_vs_fcfs=float(np.mean(delta)),
                        lo=lo,
                        hi=hi,
                        **means,
                    )
                )
    return out


def main():
    import matplotlib.pyplot as plt

    with Path("experiments/sweep.csv").open() as f:
        rows = summarize(list(csv.DictReader(f)))
    write(Path("experiments/limits.csv"), rows)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, blocks in zip(axes, [192, 384], strict=True):
        pts = []
        for name in POLICIES:
            data = [r for r in rows if r["blocks"] == blocks and r["policy"] == name]
            print(
                blocks,
                name,
                max([r["rate"] for r in data if r["within_limit"]], default="below grid"),
            )
            gp = [r["goodput"] for r in data]
            latency = [r["ttft95"] for r in data]
            ax[0].plot(RATES, gp, ".-", label=name)
            ax[1].plot(RATES, latency, ".-")
            ax[2].scatter(gp, latency, s=16)
            pts += list(zip(gp, latency, strict=True))
        ax[2].plot(*zip(*frontier(pts), strict=True), "k--", lw=1)
        for i, a in enumerate(ax):
            a.grid(alpha=0.18)
            a.set_xlabel("Mean goodput (req/s)" if i == 2 else "Target arrival rate (req/s)")
            a.set_ylabel("Mean P95 TTFT (s)" if i else "Mean goodput (req/s)")
            a.set_title(f"{blocks} KV blocks" + (" • Pareto frontier" if i == 2 else ""))
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Azure conversation replay • simulated T4 • five paired windows")
    fig.savefig("docs/load.png", dpi=145)


if __name__ == "__main__":
    main()
