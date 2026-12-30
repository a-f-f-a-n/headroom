"""Rebuild current admission-guard results without overwriting the historical pilot."""

import argparse
import json
from pathlib import Path

from benchmarks.analysis.tpot_sensitivity import rescore_archives
from benchmarks.reports.admission_report import audit
from benchmarks.reports.capacity_report import evaluate, passes, summarize, verified
from benchmarks.simulation.sweep import write
from headroom.types import RequestRecord
from headroom.workloads.capacity import SUSTAINED_RATES

CAMPAIGN = "guarded_sustained"
ROOTS = (
    Path("results/gpu_guarded_sustained"),
    Path("results/gpu_guarded_resume"),
    Path("results/gpu_guarded_final"),
)


def engine_checks(roots):
    """Count guard events across each whole run, including the inter-window gaps."""
    checks = []
    for archive, key, job in verified(roots, campaign=CAMPAIGN):
        config = json.loads(archive.read(key + "/manifest.json"))["config"]
        if job["policy"] == "fcfs":
            if config["scheduler_cls"]:
                raise ValueError("Stock reference must use the native scheduler")
            continue
        if not config["scheduler_cls"] or job["admission_mode"] != "hard":
            raise ValueError("Missing guarded scheduler")
        records = [
            RequestRecord(**json.loads(line)) for line in archive.open(key + "/records.jsonl")
        ]
        with archive.open(key + "/trace.jsonl") as trace:
            checks.append(dict(key=key, **audit(map(json.loads, trace), records, "hard")))
    return checks


def aggregate(rows):
    summary = summarize(rows, workload="sustained", rates=SUSTAINED_RATES, seeds=(1641, 1642, 1643))
    for cell in summary["series"]:
        group = [r for r in rows if (r["policy"], r["rate"]) == (cell["policy"], cell["rate"])]
        for field in ("timely_correct", "parsed", "raw", "failed", "length_stops", "preemptions"):
            cell[field] = (
                None if any(r[field] is None for r in group) else sum(r[field] for r in group)
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Directory containing the pinned 0.6B tokenizer")
    args = parser.parse_args()
    rows, diffs = evaluate(ROOTS, args.local, campaign=CAMPAIGN)
    for row in rows:
        row["passed"] = passes([row])
    summary = aggregate(rows)
    summary["guard"] = engine_checks(ROOTS)
    sensitivity = rescore_archives(ROOTS, CAMPAIGN)
    for suffix, data in (
        ("", rows),
        ("_sequences", diffs),
        ("_summary", summary["series"]),
        ("_sensitivity", sensitivity),
    ):
        write(Path(f"experiments/{CAMPAIGN}{suffix}.csv"), data)
    Path(f"experiments/{CAMPAIGN}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
