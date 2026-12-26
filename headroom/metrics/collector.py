"""Rigorous per-request and aggregate metrics collection for LLM scheduling."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from headroom.types import RequestRecord


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, q))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(values))


def jain_fairness_index(values: list[float]) -> float:
    """Compute Jain's fairness index in [0, 1] (1.0 = perfectly fair)."""
    clean = [max(0.0, float(v)) for v in values]
    if not clean:
        return 1.0
    s = sum(clean)
    sq = sum(v * v for v in clean)
    if sq <= 0.0:
        return 1.0
    return float((s * s) / (len(clean) * sq))


@dataclass
class AggregateMetrics:
    """Aggregate benchmark metrics with explicit units and provenance flag."""

    policy_name: str
    workload: str
    is_simulated: bool
    num_requests: int
    num_completed: int
    num_failed: int
    makespan_s: float

    # Latency (seconds)
    ttft_mean_s: float
    ttft_p50_s: float
    ttft_p95_s: float
    ttft_p99_s: float
    ttfat_p50_s: float
    ttfat_p95_s: float
    tpot_mean_s: float
    tpot_p95_s: float
    itl_p95_s: float
    e2e_mean_s: float
    e2e_p50_s: float
    e2e_p95_s: float
    e2e_p99_s: float
    queue_wait_mean_s: float
    queue_wait_max_s: float

    # Throughput & Goodput
    output_tokens_total: int
    output_tok_per_s: float
    request_throughput_rps: float
    slo_attainment_rate: float
    slo_goodput_rps: float
    slo_goodput_tok_per_s: float

    # Memory & Preemption
    total_preemptions: int
    preemption_rate_per_req: float
    recomputed_tokens_total: int
    recompute_overhead_ratio: float
    prefix_cache_hit_ratio: float

    # Fairness & Starvation
    starvation_count: int
    class_slo_attainment: dict[str, float] = field(default_factory=dict)
    class_jain_fairness: float = 1.0

    # Simulator-only diagnostics (None for real GPU runs unless recorded)
    peak_kv_occupancy: float | None = None
    mean_kv_occupancy: float | None = None
    scheduler_overhead_ms: float | None = None
    oracle: bool = False
    metric_version: int = 2
    timing_passes: dict[str, int] = field(default_factory=dict)
    timing_eligible: dict[str, int] = field(default_factory=dict)
    answer_completion_rate: float = 0
    truncation_rate: float = 0
    termination_coverage: float = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def timing_checks(r: RequestRecord) -> dict[str, bool]:
    pairs = {"ttft": (r.ttft_s, r.ttft_slo_s), "e2e": (r.e2e_latency_s, r.e2e_slo_s)}
    if r.ttfat_slo_s is not None:
        pairs["ttfat"] = (r.ttfat_s, r.ttfat_slo_s)
    if r.output_tokens > 1:
        pairs["tpot"] = (r.tpot_s, r.tpot_slo_s)
    return {k: value is not None and value <= deadline for k, (value, deadline) in pairs.items()}


def answer_complete(r: RequestRecord) -> bool:
    m = r.metadata
    if (
        r.status != "completed"
        or r.error
        or r.output_tokens <= r.reasoning_tokens
        or r.ttfat_s is None
        or r.e2e_latency_s is None
        or r.ttft_s is None
    ):
        return False
    if r.is_simulated:
        return True
    return (
        m.get("finish_reason") == "stop"
        and not m.get("truncated")
        and (
            not m.get("enable_thinking", r.reasoning_tokens > 0)
            or m.get("completed_thinking") is True
        )
    )


def is_slo_met(r: RequestRecord) -> bool:
    return answer_complete(r) and all(timing_checks(r).values())


def compute_metrics(
    records: list[RequestRecord],
    policy_name: str,
    workload: str,
    is_simulated: bool,
    makespan_s: float | None = None,
    starvation_threshold_s: float = 10.0,
    peak_kv_occupancy: float | None = None,
    mean_kv_occupancy: float | None = None,
    scheduler_overhead_ms: float | None = None,
    oracle: bool = False,
) -> AggregateMetrics:
    """Compute aggregate metrics from per-request records."""
    completed = [r for r in records if r.status == "completed"]
    failed = [r for r in records if r.status != "completed"]

    if makespan_s is None:
        if completed:
            start = min(r.arrival_time_s for r in records)
            end = max(
                r.completion_time_s if r.completion_time_s is not None else r.arrival_time_s
                for r in records
            )
            makespan_s = max(1e-6, end - start)
        else:
            makespan_s = 1e-6
    else:
        makespan_s = max(1e-6, makespan_s)

    ttfts = [r.ttft_s for r in completed if r.ttft_s is not None]
    ttfats = [r.ttfat_s for r in completed if r.ttfat_s is not None]
    tpots = [r.tpot_s for r in completed if r.tpot_s is not None]
    e2es = [r.e2e_latency_s for r in completed if r.e2e_latency_s is not None]
    qwaits = [r.queue_wait_s for r in records if r.queue_wait_s is not None]
    itls: list[float] = []
    for r in completed:
        itls.extend(r.itls_s)

    total_out = sum(r.output_tokens for r in completed)
    total_prompt = sum(r.prompt_tokens for r in completed)
    total_cached = sum(r.cached_prefix_tokens for r in completed)
    total_preemptions = sum(r.num_preemptions for r in records)
    total_recomputed = sum(r.recomputed_tokens for r in records)
    total_tokens_all = sum(r.output_tokens + r.prompt_tokens for r in records)

    slo_met = [r for r in completed if is_slo_met(r)]
    slo_rate = len(slo_met) / max(1, len(records))
    goodput_toks = sum(r.output_tokens for r in slo_met)

    # Per-class SLO attainment & Jain's fairness across workload classes
    by_class: dict[str, list[RequestRecord]] = {}
    for r in records:
        by_class.setdefault(r.workload_class, []).append(r)
    class_slo = {
        cls: round(sum(1 for x in items if is_slo_met(x)) / max(1, len(items)), 4)
        for cls, items in sorted(by_class.items())
    }
    fairness = jain_fairness_index(list(class_slo.values()))

    starvation_count = sum(1 for w in qwaits if w >= starvation_threshold_s)

    checks = [timing_checks(r) for r in records]
    keys = ("ttft", "ttfat", "tpot", "e2e")
    n = max(1, len(records))
    return AggregateMetrics(
        timing_passes={k: sum(c.get(k, False) for c in checks) for k in keys},
        timing_eligible={k: sum(k in c for c in checks) for k in keys},
        answer_completion_rate=sum(map(answer_complete, records)) / n,
        truncation_rate=sum(r.metadata.get("finish_reason") == "length" for r in records) / n,
        termination_coverage=sum(
            r.is_simulated or bool(r.metadata.get("finish_reason")) for r in records
        )
        / n,
        policy_name=policy_name,
        workload=workload,
        is_simulated=is_simulated,
        num_requests=len(records),
        num_completed=len(completed),
        num_failed=len(failed),
        makespan_s=round(makespan_s, 4),
        ttft_mean_s=round(_mean(ttfts), 4),
        ttft_p50_s=round(_pct(ttfts, 50), 4),
        ttft_p95_s=round(_pct(ttfts, 95), 4),
        ttft_p99_s=round(_pct(ttfts, 99), 4),
        ttfat_p50_s=round(_pct(ttfats, 50), 4),
        ttfat_p95_s=round(_pct(ttfats, 95), 4),
        tpot_mean_s=round(_mean(tpots), 5),
        tpot_p95_s=round(_pct(tpots, 95), 5),
        itl_p95_s=round(_pct(itls, 95), 5),
        e2e_mean_s=round(_mean(e2es), 4),
        e2e_p50_s=round(_pct(e2es, 50), 4),
        e2e_p95_s=round(_pct(e2es, 95), 4),
        e2e_p99_s=round(_pct(e2es, 99), 4),
        queue_wait_mean_s=round(_mean(qwaits), 4),
        queue_wait_max_s=round(max(qwaits) if qwaits else 0.0, 4),
        output_tokens_total=total_out,
        output_tok_per_s=round(total_out / makespan_s, 2),
        request_throughput_rps=round(len(completed) / makespan_s, 3),
        slo_attainment_rate=round(slo_rate, 4),
        slo_goodput_rps=round(len(slo_met) / makespan_s, 3),
        slo_goodput_tok_per_s=round(goodput_toks / makespan_s, 2),
        total_preemptions=total_preemptions,
        preemption_rate_per_req=round(total_preemptions / max(1, len(records)), 4),
        recomputed_tokens_total=total_recomputed,
        recompute_overhead_ratio=round(total_recomputed / max(1, total_tokens_all), 4),
        prefix_cache_hit_ratio=round(total_cached / max(1, total_prompt), 4),
        starvation_count=starvation_count,
        class_slo_attainment=class_slo,
        class_jain_fairness=round(fairness, 4),
        peak_kv_occupancy=round(peak_kv_occupancy, 4) if peak_kv_occupancy is not None else None,
        mean_kv_occupancy=round(mean_kv_occupancy, 4) if mean_kv_occupancy is not None else None,
        scheduler_overhead_ms=round(scheduler_overhead_ms, 3)
        if scheduler_overhead_ms is not None
        else None,
        oracle=oracle,
    )


def save_records_jsonl(records: list[RequestRecord], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(asdict(r), default=str) + "\n")


def load_records_jsonl(path: str | Path) -> list[RequestRecord]:
    p = Path(path)
    records: list[RequestRecord] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            records.append(RequestRecord(**data))
    return records


def save_summary_csv(metrics_list: list[AggregateMetrics], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not metrics_list:
        return
    rows = []
    for m in metrics_list:
        d = m.to_dict()
        d["class_slo_attainment"] = json.dumps(d["class_slo_attainment"])
        rows.append(d)
    fieldnames = list(rows[0].keys())
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
