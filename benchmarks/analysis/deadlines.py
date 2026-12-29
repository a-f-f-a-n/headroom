"""Offline decomposition of T4 misses. No hardware or model downloads required."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.simulation.sweep import write
from headroom.metrics.collector import answer_complete, is_slo_met, timing_checks
from headroom.types import RequestRecord


def summarize(rows):
    complete = [r for r in rows if answer_complete(r)]
    eligible = [r for r in complete if r.tpot_s is not None]
    gaps = []
    for r in eligible:
        chunks = r.metadata["stream_chunks"]
        if chunks[-1][0] != r.output_tokens or any(
            b[0] <= a[0] or b[1] < a[1] for a, b in zip(chunks, chunks[1:], strict=False)
        ):
            raise ValueError("Invalid stream")
        gaps.append(max(np.diff([t for _, t in chunks]), default=0))

    def passed_without(r, excluded):
        return all(v for k, v in timing_checks(r).items() if k != excluded)

    def pct(values, q):
        return float(np.percentile(values, q)) if values else None

    hits = sum(map(is_slo_met, rows))
    return dict(
        n=len(rows),
        completed=len(complete),
        hits=hits,
        first_pass=sum(timing_checks(r)["ttft"] for r in rows),
        only_tpot=sum(passed_without(r, "tpot") for r in complete) - hits,
        only_ttft=sum(passed_without(r, "ttft") for r in complete) - hits,
        tpot_eligible=len(eligible),
        tpot_miss=sum(r.tpot_s > r.tpot_slo_s for r in eligible),
        tpot_median_s=pct([r.tpot_s for r in eligible], 50),
        median_max_stream_gap_s=pct(gaps, 50),
        multi_chunk=sum(len(r.metadata["stream_chunks"]) > 1 for r in eligible),
        output_tokens=sum(r.output_tokens for r in rows),
    )


def read(root, prefix):
    ledger = json.loads((root / "usage.json").read_text())
    archive = root / "artifacts.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ledger["sha256"]:
        raise ValueError("Archive checksum mismatch")
    with ZipFile(archive) as z:
        for key, job in ledger["jobs"].items():
            if key.startswith(prefix):
                rows = [
                    RequestRecord(**json.loads(line))
                    for line in z.read(key + "/records.jsonl").splitlines()
                ]
                if len(rows) != job.get("requests", 12) or any(r.is_simulated for r in rows):
                    raise ValueError("Unexpected records")
                yield key, job, rows


def main():
    groups = defaultdict(list)
    for archive, prefix in [
        ("primary", "eval"),
        ("boundary", "eval"),
        ("sizes", "natural"),
        ("diagnostics", ("bursty", "low_load", "shared_prefix", "regime_shift")),
    ]:
        for key, job, rows in read(Path("results/gpu_" + archive), prefix):
            label = archive if prefix == "eval" else key.rsplit("-", 1)[0]
            for r in rows:
                for group in ("all", r.workload_class):
                    groups[label, job["policy"], group].append(r)
    write(
        Path("experiments/deadlines.csv"),
        [
            dict(trial=k, policy=p, group=g, **summarize(rows))
            for (k, p, g), rows in sorted(groups.items())
        ],
    )


if __name__ == "__main__":
    main()
