"""Measure overload tradeoffs without changing any scheduler's deadlines."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.reports.capacity_report import ASYNC, BASE, evaluate, verified
from benchmarks.reports.slack_report import paired
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import is_slo_met, timing_checks
from headroom.types import RequestRecord

BUDGETS = (300, 500, 750, 1000)
POLICIES = (BASE, ASYNC, "deadline")
METRICS = (
    "goodput",
    "hits",
    "ttft",
    "ttfat",
    "tpot",
    "e2e",
    "attainment",
    "tokens_s",
    "max_ttft",
    *(f"within_{b}" for b in BUDGETS),
)


def sensitivity(records, fixed, seconds):
    def timely(r):
        if fixed:
            return r.status == "completed" and all(timing_checks(r).values())
        return is_slo_met(r)

    hits = [r for r in records if timely(r)]
    result = {f"within_{b}": sum(r.ttft_s <= b / 1000 for r in hits) / seconds for b in BUDGETS}
    result["max_ttft"] = 1000 * max(r.ttft_s for r in records if r.ttft_s is not None)
    for kind in ("interactive", "long_context"):
        group = [r for r in records if r.workload_class == kind]
        result[kind + "_n"] = len(group)
        result[kind + "_hits"] = sum(timely(r) for r in group)
        times = [1000 * r.ttft_s for r in group if r.ttft_s is not None]
        result[kind + "_p95"] = float(np.percentile(times, 95)) if times else None
    return result


def enrich(rows, roots, campaign):
    index = {(r["key"], r["rate"]): r for r in rows}
    for z, key, job in verified(roots, campaign=campaign):
        phases = defaultdict(list)
        for line in z.open(key + "/records.jsonl"):
            r = RequestRecord(**json.loads(line))
            rate = (
                int(r.metadata["regime_phase"])
                if job["workload"] in ("sustained", "a100")
                else job["rate"]
            )
            phases[rate].append(r)
        for rate, records in phases.items():
            row = index[key, rate]
            row.update(sensitivity(records, row["forced"], row["seconds"]))
            row["correct_goodput"] = (
                None if row["forced"] else row["timely_correct"] / row["seconds"]
            )
    return rows


def compare(rows, policies=POLICIES):
    cells = defaultdict(dict)
    for row in rows:
        key = (row["model"], row["workload"], row["rate"])
        pair = row["policy"], row["seed"]
        if pair in cells[key]:
            raise ValueError("Duplicate trial")
        cells[key][pair] = row
    totals = []
    contrasts = {}
    for (model, workload, rate), group in sorted(cells.items()):
        seeds = sorted({s for _, s in group})
        if set(group) != {(p, s) for p in policies for s in seeds}:
            raise ValueError("Unpaired trial")
        metrics = list(METRICS)
        if not next(iter(group.values()))["forced"]:
            metrics.append("correct_goodput")
        for p in policies:
            trials = [group[p, s] for s in seeds]
            summary = dict(
                model=model,
                workload=workload,
                rate=rate,
                policy=p,
                seeds=len(seeds),
                n=sum(r["n"] for r in trials),
                correct_goodput=None,
            )
            for m in metrics:
                values = [r[m] for r in trials]
                summary[m] = (
                    sum(values) if m == "hits" else max(values) if m == "max_ttft" else mean(values)
                )
            totals.append(summary)
            if len(seeds) > 1 and p != BASE:
                for base in policies[: policies.index(p)]:
                    contrasts[f"{model} {workload} {rate} {p} minus {base}"] = {
                        m: paired([group[p, s][m] - group[base, s][m] for s in seeds])
                        for m in metrics
                    }
    return totals, contrasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--local", type=Path)
    parser.add_argument(
        "--transfer", action="store_true", help="Also rescore archived L4 and A100 trials"
    )
    args = parser.parse_args()
    if args.transfer:
        for device in ("l4", "a100"):
            roots = [Path(f"results/gpu_{device}_web")]
            transfer, _ = evaluate(roots, args.local, campaign=device)
            summary, _ = compare(enrich(transfer, roots, device), (BASE, ASYNC, "device_profile"))
            write(Path(f"experiments/overload_{device}.csv"), summary)
    rows, diffs = evaluate(args.roots, args.local, campaign="overload")
    totals, contrasts = compare(enrich(rows, args.roots, "overload"))
    for suffix, values in (("", rows), ("_summary", totals), ("_sequences", diffs)):
        write(Path("experiments/overload" + suffix + ".csv"), values)
    Path("experiments/overload.json").write_text(
        json.dumps(contrasts, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
