"""Offline diagnostics for the old parcel and three-class T4 cases."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.analysis.deadlines import read
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import answer_complete, is_slo_met, timing_checks


def stream(row):
    """Observed delivery gaps. Do not invent times for tokens delivered together."""
    chunks = row.metadata["stream_chunks"]
    if not chunks or chunks[-1][0] != row.output_tokens or chunks[0][0] < 1:
        raise ValueError("Missing stream")
    first = chunks[0][1]
    debt = 0
    gap = 0
    for (a, t), (b, u) in zip(chunks, chunks[1:], strict=False):
        if a >= b or t > u:
            raise ValueError("Unordered stream")
        gap = max(gap, u - t)
        debt = max(debt, u - first - (b - 1) * row.tpot_slo_s)
    return dict(
        max_gap_ms=1000 * gap,
        late_by_ms=1000 * debt,
        grouped=len(chunks) != row.output_tokens,
        exceeds_2x=gap > 2 * row.tpot_slo_s,
        exceeds_4x=gap > 4 * row.tpot_slo_s,
    )


def description(rows):
    streams = list(map(stream, rows))
    checks = [timing_checks(r) for r in rows]
    return dict(
        n=len(rows),
        complete=sum(map(answer_complete, rows)),
        hits=sum(map(is_slo_met, rows)),
        ttft_miss=sum(not c["ttft"] for c in checks),
        ttfat_miss=sum(not c["ttfat"] for c in checks),
        tpot_miss=sum(c.get("tpot") is False for c in checks),
        ttfat_only=sum(
            answer_complete(r) and not c["ttfat"] and all(v for k, v in c.items() if k != "ttfat")
            for c, r in zip(checks, rows, strict=True)
        ),
        grouped=sum(s["grouped"] for s in streams),
        missed_prefix=sum(s["late_by_ms"] > 1e-6 for s in streams),
        gap_2x=sum(s["exceeds_2x"] for s in streams),
        gap_4x=sum(s["exceeds_4x"] for s in streams),
        timely_but_gap_4x=sum(
            is_slo_met(r) and s["exceeds_4x"] for r, s in zip(rows, streams, strict=True)
        ),
        median_max_gap_ms=float(np.median([s["max_gap_ms"] for s in streams])),
        mean_output=mean(r.output_tokens for r in rows),
    )


def archived():
    groups = defaultdict(list)
    for archive, prefix in (
        ("paced", ("parcel", "mixed511", "mixed512")),
        ("paced_remaining", "mixed"),
        ("primary", "eval"),
        ("boundary", "eval"),
    ):
        for key, job, rows in read(Path("results/gpu_" + archive), prefix):
            trial = (
                "mixed"
                if key.startswith("mixed")
                else "parcel"
                if key.startswith("parcel")
                else archive
            )
            for r in rows:
                for cls in ("all", r.workload_class):
                    groups[trial, job["policy"], cls].append(r)
    return [
        dict(trial=t, policy=p, cls=c, **description(rows))
        for (t, p, c), rows in sorted(groups.items())
    ]


if __name__ == "__main__":
    write(Path("experiments/stream_audit.csv"), archived())
