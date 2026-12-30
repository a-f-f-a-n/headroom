"""Re-score archived sustained T4 timings. No schedule or generation is rerun."""

import json
from dataclasses import replace
from pathlib import Path

from benchmarks.reports.capacity_report import POLICIES, label, verified
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import is_slo_met
from headroom.types import RequestRecord
from headroom.workloads.capacity import SUSTAINED_RATES, WINDOW_SECONDS


def rescore(root=Path("results/gpu_caps")):
    return rescore_archives([root], "sustained")


def rescore_archives(roots, campaign):
    rows = []
    for z, key, job in verified(roots, campaign=campaign):
        records = [RequestRecord(**json.loads(line)) for line in z.open(key + "/records.jsonl")]
        for rate in SUSTAINED_RATES:
            group = [r for r in records if int(r.metadata["regime_phase"]) == rate]
            if len(group) != rate * WINDOW_SECONDS:
                raise ValueError("Incomplete sustained window")
            for factor in (1, 1.2, 1.5, 2.5):
                hits = sum(is_slo_met(replace(r, tpot_slo_s=r.tpot_slo_s * factor)) for r in group)
                rows.append(
                    dict(
                        seed=job["seed"],
                        rate=rate,
                        policy=label(job),
                        factor=factor,
                        offered=len(group),
                        hits=hits,
                    )
                )
    return sorted(rows, key=lambda r: (r["rate"], r["factor"], POLICIES.index(r["policy"])))


if __name__ == "__main__":
    write(Path("experiments/tpot_sensitivity.csv"), rescore())
