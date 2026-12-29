"""Exploratory extension of the unchanged finite Azure window comparison."""

import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from benchmarks.reports.frontier import summarize
from benchmarks.simulation.mixed import policy_for
from benchmarks.simulation.sweep import POLICIES, RATES, measure, simulate, write
from benchmarks.simulation.traces import azure


def paced(job):
    window, blocks, rate = job
    specs = azure(window, rate)
    policy = "adaptive_v3"
    return dict(
        window=window,
        blocks=blocks,
        rate=rate,
        policy=policy,
        **measure(specs, simulate(specs, blocks, policy_for(policy))),
    )


if __name__ == "__main__":
    root = Path("experiments")
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(paced, product(range(5, 10), (192, 384), RATES)))
    write(root / "paced_sweep.csv", runs)
    with (root / "sweep.csv").open() as f, (root / "paced_sweep.csv").open() as g:
        rows = list(csv.DictReader(f)) + list(csv.DictReader(g))
    write(root / "paced_limits.csv", summarize(rows, [*POLICIES, "adaptive_v3"]))
