"""Rebuild model-specific A100 comparisons from complete matched triplets."""

import argparse
import json
from pathlib import Path

from benchmarks.reports.capacity_report import ASYNC, BASE, evaluate, summarize
from benchmarks.simulation.sweep import write
from headroom.workloads.capacity import A100_RATES


def report(rows):
    summaries = {}
    for model, seeds in (("0.6B", (1701, 1703, 1705)), ("4B", (1702, 1704, 1706))):
        group = [r for r in rows if r["model"] == model]
        summaries[model] = summarize(
            group,
            workload="a100",
            rates=A100_RATES,
            seeds=seeds,
            policies=(BASE, ASYNC, "a100_profile"),
        )
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--local", type=Path)
    args = p.parse_args()
    rows, diffs = evaluate(args.roots, args.local, campaign="a100")
    summary = report(rows)
    write(Path("experiments/a100.csv"), rows)
    write(Path("experiments/a100_sequences.csv"), diffs)
    Path("experiments/a100.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
