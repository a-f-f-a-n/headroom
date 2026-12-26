"""Recompute timing independently of unavailable legacy termination data."""

import csv
import sys
from pathlib import Path

from headroom.metrics.collector import load_records_jsonl, timing_checks


def audit(path):
    rows = load_records_jsonl(path)
    checks = list(map(timing_checks, rows))
    possible = [
        r
        for r, c in zip(rows, checks, strict=True)
        if r.status == "completed"
        and r.output_tokens > r.reasoning_tokens
        and r.ttfat_s is not None
        and all(c.values())
    ]
    return dict(
        path=str(path),
        n=len(rows),
        legacy=sum(
            r.status == "completed"
            and r.e2e_latency_s is not None
            and r.e2e_latency_s <= r.e2e_slo_s
            and (r.tpot_s is None or r.tpot_s <= 1.5 * r.tpot_slo_s)
            for r in rows
        ),
        inconsistent=sum(
            r.metadata.get("completed_thinking") is False
            and r.first_answer_token_time_s is not None
            for r in rows
        ),
        known_finish=sum(bool(r.metadata.get("finish_reason")) for r in rows),
        **{
            k + "_pass": sum(c.get(k, False) for c in checks)
            for k in ("ttft", "ttfat", "tpot", "e2e")
        },
        candidate_requests=len(possible),
        candidate_tokens=sum(r.output_tokens for r in possible),
    )


def main():
    rows = [audit(p) for p in sorted(Path("results").glob("gpu*/**/records.jsonl"))]
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
