"""Independent six-way comparison on the same ten fresh seed blocks."""

from itertools import product

import numpy as np

from benchmarks.reports.mixed_report import MEASURES, ROOT, SCENARIOS, load
from benchmarks.simulation.mixed import BASE, campaign
from benchmarks.simulation.sweep import write

SEEDS = range(601, 611)
POLICIES = (*BASE[:5], "adaptive_v3")


def contrasts(data):
    rng = np.random.default_rng(610)
    n = len(SEEDS)
    draws = rng.integers(0, n, (20000, n))
    signs = np.array(list(product([-1, 1], repeat=n)))
    for p in POLICIES[:-1]:
        delta = (data["adaptive_v3"] - data[p]).mean(axis=1)
        lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5], axis=0)
        for i, k in enumerate(MEASURES):
            d = delta[:, i]
            yield dict(
                baseline=p,
                metric=k,
                delta=d.mean(),
                low=lo[i],
                high=hi[i],
                positive_seeds=int((d > 0).sum()),
                sign_flip_p=float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12)),
            )


def summary(data):
    for p in POLICIES:
        for b in (None, 64, 192):
            mask = [b is None or c[-1] == b for c in SCENARIOS]
            values = data[p][:, mask].mean(axis=(0, 1))
            yield dict(policy=p, blocks=b or "both", **dict(zip(MEASURES, values, strict=True)))


if __name__ == "__main__":
    path = ROOT / "replication.csv"
    campaign(path, SEEDS, POLICIES)
    data = load(path, SEEDS, POLICIES)
    write(ROOT / "replication_pairs.csv", list(contrasts(data)))
    write(ROOT / "replication_summary.csv", list(summary(data)))
