"""Configurable, deterministic workload generator covering 6 LLM serving regimes."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from headroom.types import RequestSpec, WorkloadClass

WORKLOAD_CATEGORIES = (
    "interactive",
    "reasoning",
    "heterogeneous",
    "bursty",
    "memory_constrained",
    "shared_prefix",
    "regime_shift",
)


@dataclass
class WorkloadConfig:
    """Parameters controlling a synthetic reproducible workload trace."""

    category: str = "heterogeneous"
    num_requests: int = 80
    arrival_rate_rps: float = 2.5
    seed: int = 42
    reasoning_fraction: float = 0.35
    fixed_length: bool = False
    prefix_groups: int = 4
    shared_prefix_tokens: int = 384

    def to_dict(self) -> dict:
        return asdict(self)


def _sample_lognormal_int(
    rng: np.random.Generator,
    median: float,
    sigma: float,
    low: int,
    high: int,
) -> int:
    val = float(rng.lognormal(mean=math.log(max(1.0, median)), sigma=sigma))
    return int(max(low, min(high, round(val))))


def _build_single_request(
    rng: np.random.Generator,
    idx: int,
    arrival_time_s: float,
    wclass: WorkloadClass,
    cfg: WorkloadConfig,
) -> RequestSpec:
    req_id = f"{cfg.category}-{idx:04d}"
    if wclass == WorkloadClass.INTERACTIVE:
        prompt = 64 if cfg.fixed_length else _sample_lognormal_int(rng, 72, 0.45, 24, 256)
        out = 48 if cfg.fixed_length else _sample_lognormal_int(rng, 48, 0.50, 12, 160)
        return RequestSpec(
            request_id=req_id,
            arrival_time_s=arrival_time_s,
            prompt_tokens=prompt,
            target_output_tokens=out,
            reasoning_tokens=0,
            workload_class=wclass,
            priority=1,
            ttft_slo_s=0.6,
            ttfat_slo_s=0.6,
            tpot_slo_s=0.05,
            e2e_slo_s=4.5,
        )

    if wclass == WorkloadClass.REASONING:
        prompt = 192 if cfg.fixed_length else _sample_lognormal_int(rng, 180, 0.45, 64, 512)
        reasoning = 320 if cfg.fixed_length else _sample_lognormal_int(rng, 280, 0.70, 80, 1100)
        answer = 96 if cfg.fixed_length else _sample_lognormal_int(rng, 90, 0.45, 24, 256)
        out = reasoning + answer
        return RequestSpec(
            request_id=req_id,
            arrival_time_s=arrival_time_s,
            prompt_tokens=prompt,
            target_output_tokens=out,
            reasoning_tokens=reasoning,
            workload_class=wclass,
            priority=0,
            ttft_slo_s=1.5,
            ttfat_slo_s=18.0,
            tpot_slo_s=0.06,
            e2e_slo_s=28.0,
        )

    if wclass == WorkloadClass.SHARED_PREFIX:
        group_idx = int(rng.integers(0, max(1, cfg.prefix_groups)))
        suffix = 64 if cfg.fixed_length else _sample_lognormal_int(rng, 80, 0.5, 24, 256)
        prefix = max(32, cfg.shared_prefix_tokens)
        out = 64 if cfg.fixed_length else _sample_lognormal_int(rng, 64, 0.45, 16, 220)
        return RequestSpec(
            request_id=req_id,
            arrival_time_s=arrival_time_s,
            prompt_tokens=prefix + suffix,
            target_output_tokens=out,
            reasoning_tokens=0,
            prefix_group_id=f"prefix-{group_idx}",
            shared_prefix_tokens=prefix,
            workload_class=wclass,
            priority=1,
            ttft_slo_s=0.9,
            ttfat_slo_s=0.9,
            tpot_slo_s=0.05,
            e2e_slo_s=6.0,
        )

    # LONG_CONTEXT
    prompt = 1024 if cfg.fixed_length else _sample_lognormal_int(rng, 960, 0.35, 512, 2048)
    out = 256 if cfg.fixed_length else _sample_lognormal_int(rng, 280, 0.55, 96, 800)
    return RequestSpec(
        request_id=req_id,
        arrival_time_s=arrival_time_s,
        prompt_tokens=prompt,
        target_output_tokens=out,
        reasoning_tokens=0,
        workload_class=WorkloadClass.LONG_CONTEXT,
        priority=0,
        ttft_slo_s=2.0,
        ttfat_slo_s=2.0,
        tpot_slo_s=0.06,
        e2e_slo_s=22.0,
    )


def generate_workload(cfg: WorkloadConfig) -> list[RequestSpec]:
    """Generate a deterministic list of ``RequestSpec`` sorted by arrival time."""
    if cfg.category not in WORKLOAD_CATEGORIES:
        raise ValueError(
            f"Unknown workload category {cfg.category!r}. Expected one of {WORKLOAD_CATEGORIES}."
        )
    if cfg.num_requests <= 0:
        return []
    if cfg.arrival_rate_rps <= 0:
        raise ValueError("arrival_rate_rps must be > 0")

    rng = np.random.default_rng(cfg.seed)
    requests: list[RequestSpec] = []
    t = 0.0

    for i in range(cfg.num_requests):
        regime_phase: int | None = None
        if cfg.category == "regime_shift":
            n1 = cfg.num_requests // 3
            n2 = (2 * cfg.num_requests) // 3
            if i < n1:
                regime_phase = 1
                t += float(rng.exponential(1.0 / 2.5))
                wclass = WorkloadClass.INTERACTIVE
            elif i < n2:
                regime_phase = 2
                t += float(rng.exponential(1.0 / 1.5))
                wclass = WorkloadClass.REASONING if (i % 2 == 0) else WorkloadClass.LONG_CONTEXT
            else:
                regime_phase = 3
                t += float(rng.exponential(1.0 / 1.8))
                u = rng.random()
                if u < 0.60:
                    wclass = WorkloadClass.INTERACTIVE
                elif u < 0.80:
                    wclass = WorkloadClass.REASONING
                else:
                    wclass = WorkloadClass.LONG_CONTEXT
        elif cfg.category == "bursty":
            # Alternating quiet windows and 5x arrival spikes.
            in_spike = (i % 20) < 10
            rate = cfg.arrival_rate_rps * (5.0 if in_spike else 0.4)
            t += float(rng.exponential(1.0 / rate))
            wclass = (
                WorkloadClass.REASONING
                if rng.random() < cfg.reasoning_fraction
                else WorkloadClass.INTERACTIVE
            )
        else:
            t += float(rng.exponential(1.0 / cfg.arrival_rate_rps))
            if cfg.category == "interactive":
                wclass = WorkloadClass.INTERACTIVE
            elif cfg.category == "reasoning":
                wclass = WorkloadClass.REASONING
            elif cfg.category == "shared_prefix":
                wclass = WorkloadClass.SHARED_PREFIX
            elif cfg.category == "memory_constrained":
                wclass = (
                    WorkloadClass.LONG_CONTEXT
                    if rng.random() < 0.6
                    else WorkloadClass.REASONING
                )
            else:  # heterogeneous
                wclass = (
                    WorkloadClass.REASONING
                    if rng.random() < cfg.reasoning_fraction
                    else WorkloadClass.INTERACTIVE
                )

        spec = _build_single_request(rng, i, round(t, 6), wclass, cfg)
        if regime_phase is not None:
            spec.metadata["regime_phase"] = regime_phase
        requests.append(spec)

    return requests
