"""Conditional scheduler interval fit with an unseen seed split. No GPU kernel claims."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.campaign import plan
from benchmarks.simulation.sweep import write

ROOT = Path("experiments/regression")


def nonnegative(x, y):
    """Exact small nonnegative least-squares fit by enumerating active columns."""
    best = np.zeros(x.shape[1])
    cost = y @ y
    for size in range(1, x.shape[1] + 1):
        for cols in combinations(range(x.shape[1]), size):
            a = x[:, cols]
            w = np.linalg.lstsq(a, y, rcond=None)[0]
            if np.any(w < 0):
                continue
            e = a @ w - y
            if e @ e < cost:
                best[:] = 0
                best[list(cols)] = w
                cost = e @ e
    return best


def calibration(path):
    jobs = plan("regression")
    with path.open() as f:
        rows = [
            r for r in csv.DictReader(f) if r["key"].startswith("factor") and int(r["continuous"])
        ]
    seeds = np.array([jobs[r["key"]]["seed"] for r in rows])
    if set(seeds) != {510, 711, 712, 713, 714}:
        raise ValueError("Incomplete seeds")
    train = seeds <= 712
    policies = np.array([jobs[r["key"]]["policy"] for r in rows])

    def column(key):
        return np.array([float(r[key]) for r in rows])

    y = column("gap_ms")
    pre, dec = column("prompt"), column("granted")
    x = np.column_stack([np.ones(len(y)), pre, dec, column("kv"), (pre > 0) & (dec > 0)])
    for label, n in (("median", 1), ("linear", 3), ("mixed", 5)):
        weights = np.array([np.median(y[train])]) if n == 1 else nonnegative(x[train, :n], y[train])
        residual = x[:, :n] @ weights - y
        for name in ["all", *sorted(set(policies))]:
            test = ~train if name == "all" else (~train) & (policies == name)
            d = residual[test]
            yield dict(
                model=label,
                policy=name,
                train=int(train.sum()),
                test=int(test.sum()),
                mae_ms=np.abs(d).mean(),
                bias_ms=d.mean(),
                p95_error_ms=np.percentile(abs(d), 95),
                coefficients=" ".join(f"{w:.7f}" for w in weights),
            )


if __name__ == "__main__":
    write(ROOT / "calibration.csv", list(calibration(ROOT / "steps.csv")))
