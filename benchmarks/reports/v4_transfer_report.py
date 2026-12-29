"""Verify and summarize the frozen T4 transfer matrix."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.campaign import plan
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import is_slo_met, timing_checks
from headroom.types import RequestRecord
from scripts.campaign_report import report


def summarize(key, run, records, adaptive):
    if len(records) != run["n"] or not all(r.ttft_s is not None for r in records):
        raise ValueError("Missing first tokens")
    budgets = [
        r.metadata.get("thinking_token_budget") for r in records if r.metadata["enable_thinking"]
    ]
    if adaptive and (
        not budgets or any(not isinstance(b, int) or not 512 <= b <= 1536 for b in budgets)
    ):
        raise ValueError("Missing thinking budgets")
    if not adaptive and any(b is not None for b in budgets):
        raise ValueError("Unexpected budget")
    delay = float(np.percentile([1000 * r.ttft_s for r in records], 95))
    hits = sum(map(is_slo_met, records))
    if hits != run["slo_passes"] or abs(delay - 1000 * run["ttft_p95_s"]) > 0.051:
        raise ValueError("Timing mismatch")
    gaps = [
        1000 * (b[1] - a[1])
        for r in records
        for chunks in [r.metadata["stream_chunks"]]
        for a, b in zip(chunks, chunks[1:], strict=False)
    ]
    return dict(
        key=key,
        policy=run["policy"],
        adaptive=adaptive,
        model=run["model"],
        n=len(records),
        hits=hits,
        attainment=hits / len(records),
        p95_ms=delay,
        joint=int(delay < 300 and hits >= 0.99 * len(records)),
        **{
            k: run.get(k)
            for k in [
                "answers",
                "truncated",
                "failed",
                "goodput",
                "correct",
                "retrieved",
                "ttfat_p95_s",
                "tpot_p95_s",
                "preemptions",
                "peak_kv",
            ]
        },
        max_gap_ms=max(gaps, default=None),
        **{
            "miss_" + m: sum(timing_checks(r).get(m) is False for r in records)
            for m in ["ttft", "ttfat", "tpot", "e2e"]
        },
        thinking=sum(r.reasoning_tokens for r in records),
        budget_min=min(budgets) if adaptive else None,
        budget_max=max(budgets) if adaptive else None,
    )


def audit(root, local):
    log = json.loads((root / "usage.json").read_text())
    if log["gpu"] != "T4" or log["jobs"] != plan("v4_transfer") or log["stage"] != "complete":
        raise ValueError("Expected the complete T4 transfer plan")
    data = report(root, local)
    rows = []
    with ZipFile(root / "artifacts.zip") as z:
        for k, run in data["runs"].items():
            if "T4" not in run["gpu_type"]:
                raise ValueError("Hardware mismatch")
            records = [RequestRecord(**r) for r in map(json.loads, z.open(k + "/records.jsonl"))]
            rows.append(summarize(k, run, records, log["jobs"][k].get("adaptive_thinking", False)))
    return data, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    data, rows = audit(args.root, args.local)
    write(Path("experiments/v4_transfer.csv"), rows)
    Path("experiments/v4_transfer.json").write_text(
        json.dumps(data, allow_nan=False, indent=2) + "\n"
    )
