"""Attribute first-token time within the slowest 5% of each sustained T4 window."""

import json
from itertools import pairwise
from math import ceil
from pathlib import Path
from statistics import mean

from benchmarks.reports.capacity_report import BASE, label, verified
from benchmarks.simulation.sweep import write
from headroom.types import RequestRecord
from headroom.workloads.capacity import SUSTAINED_RATES, WINDOW_SECONDS


def attribution(records):
    if any(r.ttft_s is None for r in records):
        raise ValueError("Missing first token")
    tail = sorted(records, key=lambda r: r.ttft_s, reverse=True)[: ceil(len(records) / 20)]
    phases = []
    for r in tail:
        times = [
            r.arrival_time_s,
            r.metadata["engine_admitted_s"],
            r.first_scheduled_time_s,
            r.first_token_time_s,
        ]
        if None in times or times != sorted(times):
            raise ValueError("Invalid first-token timeline")
        phases.append([(b - a) * 1000 for a, b in pairwise(times)])
    ingress, queue, generation = map(mean, zip(*phases, strict=True))
    return dict(
        n=len(tail),
        long=sum(r.workload_class == "long_context" for r in tail),
        ingress_ms=ingress,
        queue_ms=queue,
        scheduled_to_token_ms=generation,
        ttft_ms=mean(r.ttft_s for r in tail) * 1000,
    )


def report(root=Path("results/gpu_caps")):
    rows = []
    for z, key, job in verified([root], campaign="sustained"):
        if label(job) == BASE:  # Stock lacks scheduler event timestamps.
            continue
        records = [RequestRecord(**json.loads(line)) for line in z.open(key + "/records.jsonl")]
        for rate in SUSTAINED_RATES:
            group = [r for r in records if int(r.metadata["regime_phase"]) == rate]
            if len(group) != rate * WINDOW_SECONDS:
                raise ValueError("Incomplete sustained window")
            rows.append(dict(policy=label(job), rate=rate, **attribution(group)))
    return rows


if __name__ == "__main__":
    write(Path("experiments/ttft_tail.csv"), report())
