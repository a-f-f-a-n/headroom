"""Explore the remaining pace misses using separate client and scheduler clocks."""

from statistics import median

import numpy as np

from benchmarks.plots.decoder_view import NAMES
from benchmarks.reports.regression_tables import ROOT, read_csv
from benchmarks.simulation.sweep import write


def diagnose(runs, requests):
    for policy in NAMES:
        keys = {r["key"] for r in runs if r["key"].startswith("factor") and r["policy"] == policy}
        for cls in ("interactive", "long_context"):
            rows = [r for r in requests if r["key"] in keys and r["cls"] == cls]
            target = {float(r["target"]) for r in rows}
            if len(target) != 1:
                raise ValueError("Expected uniform class target")
            limit = target.pop()
            yield dict(
                policy=policy,
                cls=cls,
                n=len(rows),
                hits=sum(int(r["passed"]) for r in rows),
                target_ms=1000 * limit,
                median_ms=1000 * median(float(r["tpot"]) for r in rows),
                p95_ms=1000 * np.percentile([float(r["tpot"]) for r in rows], 95),
                gap_4x=sum(float(r["max_chunk_gap"]) > 4 * limit for r in rows),
                pace_miss=sum(not int(r["pass_tpot"]) for r in rows),
                within_10ms_over=sum(limit < float(r["tpot"]) <= limit + 0.01 for r in rows),
            )


def intervals(runs, steps):
    for policy in NAMES:
        keys = {r["key"] for r in runs if r["key"].startswith("factor") and r["policy"] == policy}
        for mixed in (False, True):
            times = [
                float(r["gap_ms"])
                for r in steps
                if r["key"] in keys
                and int(r["continuous"])
                and int(r["granted"])
                and bool(int(r["prompt"])) == mixed
            ]
            yield dict(
                policy=policy,
                mixed=int(mixed),
                n=len(times),
                median_ms=median(times),
                p95_ms=np.percentile(times, 95),
                over_50=sum(x > 50 for x in times),
            )


if __name__ == "__main__":
    runs, steps = read_csv("runs.csv"), read_csv("steps.csv")
    write(ROOT / "classes.csv", list(diagnose(runs, read_csv("requests.csv"))))
    write(ROOT / "intervals.csv", list(intervals(runs, steps)))
