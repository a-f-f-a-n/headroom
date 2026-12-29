"""Evaluate the frozen T4 comparison. Reject partial archives and unmatched inputs."""

import argparse
import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.campaign import plan
from benchmarks.reports.regression import V2, service
from benchmarks.simulation.guarded_replay import class_misses
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import is_slo_met
from headroom.types import RequestRecord
from scripts.campaign_report import report

V4 = "guarded_v4"


def evaluate(rows):
    pairs = {(r["seed"], r["policy"]): r for r in rows}
    seeds = range(801, 809)
    if len(rows) != 16 or set(pairs) != set(product(seeds, [V2, V4])):
        raise ValueError("Expected eight complete pairs")
    rng = np.random.default_rng(2026)
    idx = rng.integers(8, size=(10000, 8))
    signs = np.array(list(product([-1, 1], repeat=8)))
    tests = {}
    for field in (
        "goodput",
        "slo_passes",
        "short",
        "docs",
        "ttft_p95_s",
        "gap_max_ms",
        "correct",
        "correct_goodput",
        "retrieval_goodput",
    ):
        delta = np.array([pairs[s, V4][field] - pairs[s, V2][field] for s in seeds])
        tests[field] = dict(
            mean=float(delta.mean()),
            deltas=delta.tolist(),
            ci95=np.percentile(delta[idx].mean(axis=1), [2.5, 97.5]).tolist(),
            sign_flip_p=float(
                np.mean(np.abs((delta * signs).mean(axis=1)) >= abs(delta.mean()) - 1e-12)
            ),
        )
    checks = dict(
        goodput=tests["goodput"]["ci95"][0] > 0,
        short=tests["short"]["mean"] >= 0,
        docs=tests["docs"]["mean"] >= 0,
        strict=tests["correct"]["mean"] >= 0,
        complete=all(not r["failed"] and not r["truncated"] and r["answers"] == 96 for r in rows),
        service=all(not r["skips"] for r in rows if r["policy"] == V4),
    )
    return dict(contrasts=tests, checks=checks, passes=all(checks.values()))


def audit(root, local):
    ledger = json.loads((root / "usage.json").read_text())
    if ledger["stage"] != "complete" or ledger["jobs"] != plan("guarded") or ledger["gpu"] != "T4":
        raise ValueError("Unexpected experiment")
    result = report(root, local)
    rows = []
    with ZipFile(root / "artifacts.zip") as z:
        for key, run in result["runs"].items():
            if "T4" not in run["gpu_type"] or run["n"] != 96:
                raise ValueError("Hardware or sample mismatch")
            records = [
                RequestRecord(**json.loads(line))
                for line in z.read(key + "/records.jsonl").splitlines()
            ]
            with z.open(key + "/trace.jsonl") as f:
                _, skips, _, _ = service(map(json.loads, f), records)
            gaps = [
                b[1] - a[1]
                for r in records
                for chunks in [r.metadata["stream_chunks"]]
                for a, b in zip(chunks, chunks[1:], strict=False)
            ]
            rows.append(
                dict(
                    key=key,
                    **{k: v for k, v in run.items() if not isinstance(v, dict)},
                    short=sum(is_slo_met(r) for r in records if r.workload_class == "interactive"),
                    docs=sum(is_slo_met(r) for r in records if r.workload_class == "long_context"),
                    **class_misses(records),
                    skips=sum(skips.values()),
                    gap_max_ms=1000 * max(gaps),
                )
            )
    return rows, dict(changed_sequences=result["changed_sequences"], **evaluate(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    rows, report_data = audit(args.root, args.local)
    write(Path("experiments/guarded_gpu.csv"), rows)
    Path("experiments/guarded_gpu.json").write_text(
        json.dumps(report_data, indent=2, allow_nan=False) + "\n"
    )
    print(report_data["checks"])
