"""Exploratory single-parameter calibration on development station lookups."""

import json
from pathlib import Path

from benchmarks.simulation.campaign_replay import replay


def main():
    primary = Path("results/gpu_primary")
    scores = {}
    for n in range(5, 26):
        scale = n / 20
        dev = replay(primary, development=True, prefill_scale=scale)
        scores[scale] = dev["makespan_mape_pct"]
    best = min(scores, key=scores.get)
    results = dict(development_mape=scores, scale=best)
    for name in ("primary", "boundary"):
        results[name] = replay(Path("results/gpu_" + name), prefill_scale=best)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
