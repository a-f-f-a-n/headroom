"""Summarize equally weighted matched trials. Cache sizes share the same seed."""

import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from benchmarks.simulation.expanded import MODELS, POLICIES, V2
from benchmarks.simulation.sweep import write


def summarize(rows, workloads, sizes):
    groups = defaultdict(dict)
    for row in rows:
        key = row["workload"], row["model"], row["policy"]
        pair = int(row["seed"]), int(row["blocks"])
        if pair in groups[key]:
            raise ValueError("Duplicate trial")
        groups[key][pair] = row
    expected = set(product(range(910, 913), sizes))
    if set(groups) != set(product(workloads, MODELS, POLICIES)) or any(
        set(group) != expected for group in groups.values()
    ):
        raise ValueError("Incomplete matched design")
    for (workload, model, policy), group in groups.items():
        baseline = groups[workload, model, V2]
        deltas = [
            mean(float(group[s, b]["goodput"]) - float(baseline[s, b]["goodput"]) for b in sizes)
            for s in range(910, 913)
        ]
        yield dict(
            workload=workload,
            model=model,
            policy=policy,
            delta_vs_v2=mean(deltas),
            min_seed_delta=min(deltas),
            max_seed_delta=max(deltas),
            **{
                k: mean(float(r[k]) for r in group.values())
                for k in ("goodput", "attainment", "ttft95", "ttfat95", "overhead_pct")
            },
            **{
                k: sum(int(r[k]) for r in group.values())
                for k in (
                    "n",
                    "hits",
                    "failed",
                    "preemptions",
                    "recomputed",
                    "miss_tpot",
                    "interactive",
                    "interactive_hits",
                    "long_context",
                    "long_context_hits",
                    "reasoning",
                    "reasoning_hits",
                    "shared_prefix",
                    "shared_prefix_hits",
                )
            },
        )


if __name__ == "__main__":
    summary = []
    for name, workloads, sizes in [
        ("synthetic", ("dynamic", "shared_prefix", "bursty", "memory_constrained"), (64, 192)),
        ("public", ("azure", "burst"), (128, 384)),
    ]:
        with Path(f"experiments/v4_{name}.csv").open() as f:
            summary.extend(summarize(csv.DictReader(f), workloads, sizes))
    write(Path("experiments/v4_summary.csv"), summary)
