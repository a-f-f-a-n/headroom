"""Rebuild paired T4 phase ablations from verified assignment archives."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from benchmarks.reports.capacity_report import ASYNC, BASE, evaluate, passes, verified
from benchmarks.reports.slack_report import paired
from benchmarks.simulation.sweep import write
from headroom.engine.phase_guard import MODES
from headroom.metrics.collector import is_slo_met
from headroom.types import RequestRecord

METRICS = (
    "hits",
    "ttft",
    "ttfat",
    "tpot",
    "e2e",
    "goodput",
    "timely_correct",
    "interactive_misses",
    "long_context_misses",
)


def summary(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["seed"] in groups[r["policy"]]:
            raise ValueError("Duplicate seed")
        groups[r["policy"]][r["seed"]] = r
    seeds = (1801, 1802, 1803)
    if set(groups) != {BASE, ASYNC, *MODES} or any(
        sorted(g) != list(seeds) for g in groups.values()
    ):
        raise ValueError("Require all matched seeds")
    totals = {}
    for name, group in groups.items():
        g = list(group.values())
        totals[name] = dict(
            passed=passes(g),
            worst_ttft=max(r["ttft"] for r in g),
            **{
                m: mean(r[m] for r in g)
                if m in ("ttft", "ttfat", "tpot", "e2e", "goodput")
                else sum(r[m] for r in g)
                for m in (*METRICS, "n", "failed", "length_stops", "parsed", "raw")
            },
        )
    pairs = [(name, b) for b in (BASE, ASYNC) for name in groups if name != b]
    pairs.extend(
        [
            ("direct", "profile"),
            *((name, "direct") for name in ("feedback", "deadline", "tiles", "full")),
        ]
    )
    contrasts = {
        f"{a} minus {b}": {
            m: paired([groups[a][s][m] - groups[b][s][m] for s in seeds]) for m in METRICS
        }
        for a, b in pairs
    }
    return dict(totals=totals, contrasts=contrasts)


def report(roots, local):
    rows, changes = evaluate(roots, local, campaign="phase_t4")
    by_key = {r["key"]: r for r in rows}
    telemetry = []
    for z, key, job in verified(roots, campaign="phase_t4"):
        records = [RequestRecord(**json.loads(line)) for line in z.open(key + "/records.jsonl")]
        for category in ("interactive", "long_context"):
            by_key[key][category + "_misses"] = sum(
                r.workload_class == category and not is_slo_met(r) for r in records
            )
        if not job.get("phase_variant"):
            continue
        events = list(map(json.loads, z.open(key + "/trace.jsonl")))
        start = min(
            e["monotonic_s"]
            for e in events
            if e["event"] == "enqueue" and not e["request_id"].startswith("warmup")
        )
        for phase in ("decode", "prefill", "mixed"):
            samples = [
                e
                for e in events
                if e["event"] == "completion" and e["issued_s"] >= start and e["phase"] == phase
            ]
            if samples:
                telemetry.append(
                    dict(
                        key=key,
                        variant=job["phase_variant"],
                        phase=phase,
                        n=len(samples),
                        urgent=sum(e["urgent"] for e in samples),
                        forecast_mae_ms=mean(
                            1000 * abs(e["completed_s"] - e["projected_s"]) for e in samples
                        ),
                        bias_ms=mean(1000 * (e["projected_s"] - e["completed_s"]) for e in samples),
                    )
                )
    results = summary(rows)
    for suffix, data in (("", rows), ("_sequences", changes), ("_timing", telemetry)):
        write(Path(f"experiments/phase_t4{suffix}.csv"), data)
    Path("experiments/phase_t4.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    report(args.roots, args.local)
