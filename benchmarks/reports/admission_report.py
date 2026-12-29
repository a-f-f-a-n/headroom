"""Audit the matched async T4 backfill tests, including scheduler-side targets."""

import json
from pathlib import Path

import numpy as np

from benchmarks.reports.capacity_report import describe, verified
from benchmarks.reports.slack_report import paired
from benchmarks.simulation.sweep import write
from headroom.engine.service import ServiceTargets
from headroom.engine.vllm_runner import _normalize_vllm_req_id
from headroom.types import RequestRecord


def audit(events, records, mode):
    targets = {}
    steps = blocked = 0
    for event in events:
        if event["event"] == "enqueue":
            targets[_normalize_vllm_req_id(event["request_id"])] = event
        if event["event"] == "step":
            steps += 1
            if event["step"] != steps:
                raise ValueError("Incomplete step trace")
            blocked += event["blocked_for_age"]
    if not steps or (mode == "off" and blocked):
        raise ValueError("Invalid admission telemetry")
    for record in records:
        actual = targets[record.request_id]
        expected = ServiceTargets.from_view(record).extra_args()["headroom"]
        if any(actual[k] != v for k, v in expected.items()):
            raise ValueError("Engine service targets differ from client")
    return dict(steps=steps, blocked_steps=blocked)


def tails(records):
    result = {}
    for label, subset in [
        ("all", records),
        ("long", [r for r in records if r.workload_class == "long_context"]),
        ("short", [r for r in records if r.workload_class == "interactive"]),
    ]:
        result[label + "_n"] = len(subset)
        for metric in ("queue_wait_s", "ttft_s"):
            values = [getattr(r, metric) * 1000 for r in subset if getattr(r, metric) is not None]
            key = label + "_" + metric.removesuffix("_s")
            result[key + "_missing"] = len(subset) - len(values)
            result[key + "_p95_ms"] = float(np.percentile(values, 95)) if values else None
            result[key + "_max_ms"] = max(values, default=None)
    return result


def evaluate(root=Path("results/gpu_admission")):
    rows = []
    outputs = {}
    for z, key, job in verified([root], campaign="admission"):
        records = [RequestRecord(**json.loads(line)) for line in z.open(key + "/records.jsonl")]
        stats, _ = describe(records, job["rate"], 0, job["fixed"])
        mode = job["admission_mode"]
        with z.open(key + "/trace.jsonl") as trace:
            telemetry = audit(map(json.loads, trace), records, mode)
        outputs[job["seed"], mode] = {r.request_id: r.metadata["output_ids"] for r in records}
        rows.append(
            dict(
                source=job["workload"],
                seed=job["seed"],
                mode=mode,
                preemptions=sum(r.num_preemptions for r in records),
                **telemetry,
                **stats,
                **tails(records),
            )
        )
    for row in rows:
        control = outputs[row["seed"], "off"]
        guard = outputs[row["seed"], "hard"]
        row["pair_sequence_diffs"] = sum(guard[k] != v for k, v in control.items())
    return rows


def contrasts(rows):
    by_pair = {(r["seed"], r["mode"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    result = []
    for metric in ("hits", "goodput", "all_queue_wait_max_ms", "ttft", "ttfat", "tpot", "e2e"):
        stats = paired([by_pair[s, "hard"][metric] - by_pair[s, "off"][metric] for s in seeds])
        lo, hi = stats["ci95"]
        result.append(
            dict(
                metric=metric,
                pairs=len(seeds),
                mean=stats["mean"],
                low=lo,
                high=hi,
                p=stats["sign_flip_p"],
            )
        )
    return result


if __name__ == "__main__":
    rows = evaluate()
    write(Path("experiments/admission_gpu.csv"), rows)
    write(Path("experiments/admission_pairs.csv"), contrasts(rows))
