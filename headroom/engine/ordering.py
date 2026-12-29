"""Latency budgets and waiting-queue priorities."""

from __future__ import annotations

from typing import Any

from headroom.engine.policy_config import GUARDED, V2_POLICIES, HeadroomVLLMConfig
from headroom.engine.telemetry import OnlineEngineTelemetry, infer_class_and_slo


def _est_output_tokens(
    wclass: str,
    generated_tokens: int,
    telemetry: OnlineEngineTelemetry | None = None,
    request_id: str = "",
) -> float:
    if telemetry is not None:
        rid = request_id or {
            "interactive": "int-",
            "reasoning": "rea-",
            "shared_prefix": "pfx-",
            "long_context": "lng-",
        }.get(wclass, "int-")
        return telemetry.estimate_remaining_output(rid, generated_tokens)
    prior = {
        "interactive": 64.0,
        "reasoning": 450.0,
        "shared_prefix": 64.0,
        "long_context": 220.0,
    }.get(wclass, 128.0)
    if generated_tokens >= prior:
        return float(max(32.0, 0.5 * generated_tokens))
    return float(max(8.0, prior - generated_tokens))


def _latency_budget_s(
    request_id: str,
    arrival_time: float,
    prompt_tokens: int,
    cached_tokens: int,
    generated_tokens: int,
    now_s: float,
    cfg: HeadroomVLLMConfig,
    num_computed_tokens: int = 0,
    telemetry: OnlineEngineTelemetry | None = None,
) -> float:
    wclass, e2e_slo_s = infer_class_and_slo(request_id)
    elapsed = max(0.0, now_s - arrival_time)
    if num_computed_tokens > 0:
        uncached = max(0, prompt_tokens - max(cached_tokens, num_computed_tokens))
    else:
        uncached = max(0, prompt_tokens - cached_tokens)
    use_live = cfg.policy in V2_POLICIES and telemetry is not None
    prefill_rate = (
        telemetry.ewma_prefill_tok_s
        if use_live and telemetry is not None
        else cfg.est_prefill_tok_s
    )
    decode_rate = (
        telemetry.ewma_decode_tok_s if use_live and telemetry is not None else cfg.est_decode_tok_s
    )
    est_out = _est_output_tokens(
        wclass,
        generated_tokens,
        telemetry=telemetry if use_live else None,
        request_id=request_id,
    )
    est_rem = (
        uncached / max(1.0, prefill_rate) + est_out / max(1.0, decode_rate)
    ) * cfg.uncertainty_margin
    return e2e_slo_s - elapsed - est_rem


def _is_reasoning_high_prio(
    request_id: str,
    generated_tokens: int,
    in_reasoning: bool,
    num_computed_tokens: int,
    cfg: HeadroomVLLMConfig,
) -> bool:
    wclass, _ = infer_class_and_slo(request_id)
    if num_computed_tokens == 0 and wclass == "interactive":
        return True
    if in_reasoning and generated_tokens < cfg.reasoning_demotion_tokens:
        return True
    return False


def score_waiting_request(
    request_id: str,
    arrival_time: float,
    prompt_tokens: int,
    cached_tokens: int,
    generated_tokens: int,
    num_computed_tokens: int,
    in_reasoning: bool,
    kv_usage: float,
    now_s: float,
    cfg: HeadroomVLLMConfig,
    telemetry: OnlineEngineTelemetry | None = None,
) -> tuple[Any, ...]:
    """Return sort key (smaller tuple = higher priority) for waiting/preempted requests."""
    if cfg.policy == "fcfs_instrumented":
        return (arrival_time, request_id)

    if cfg.policy == "nested_wait":
        if kv_usage >= 0.78:
            return (max(0, prompt_tokens - cached_tokens), arrival_time, request_id)
        return (arrival_time, request_id)

    if cfg.policy == "pascal_phase":
        hi = _is_reasoning_high_prio(
            request_id, generated_tokens, in_reasoning, num_computed_tokens, cfg
        )
        return (0 if hi else 1, arrival_time, request_id)

    age = max(0.0, now_s - arrival_time)
    wclass, e2e_slo_s = infer_class_and_slo(request_id)

    if cfg.policy in V2_POLICIES:
        # SLO-proportional starvation prevents long_context (22s SLO) from jumping ahead at 6s.
        starve_limit = max(2.5, cfg.starvation_slo_frac * e2e_slo_s)
        if age >= starve_limit:
            return (0, -(age / max(1.0, e2e_slo_s)), arrival_time, request_id)

        budget = _latency_budget_s(
            request_id,
            arrival_time,
            prompt_tokens,
            cached_tokens,
            generated_tokens,
            now_s,
            cfg,
            num_computed_tokens=num_computed_tokens,
            telemetry=telemetry,
        )
        score = 0.0
        if budget >= 0.0:
            score += 10.0 / (0.25 + budget)
        else:
            score -= min(4.0, 0.5 * abs(budget))

        if wclass == "interactive" and num_computed_tokens == 0:
            score += 3.0
        elif in_reasoning and generated_tokens < cfg.reasoning_demotion_tokens:
            score += 2.0
        elif wclass == "reasoning" and generated_tokens > 0 and not in_reasoning:
            score -= 0.5

        if prompt_tokens > 0 and cached_tokens > 0:
            score += 2.5 * (cached_tokens / prompt_tokens)

        # Under high KV pressure, favor smaller uncached prompts so short jobs slip through.
        if kv_usage >= 0.78:
            uncached_prompt = max(0, prompt_tokens - max(cached_tokens, num_computed_tokens))
            score -= min(4.0, 0.004 * uncached_prompt)

        if (
            cfg.policy in GUARDED
            and wclass == "reasoning"
            and (not generated_tokens or in_reasoning)
        ):
            score += 2.5
        # Normalized aging inside Tier 1.
        score += 2.0 * (age / max(1.0, e2e_slo_s))
        return (1, -score, arrival_time, request_id)

    # headroom_adaptive (v1)
    if age >= cfg.starvation_threshold_s:
        return (0, -age, arrival_time, request_id)

    budget = _latency_budget_s(
        request_id,
        arrival_time,
        prompt_tokens,
        cached_tokens,
        generated_tokens,
        now_s,
        cfg,
        num_computed_tokens=num_computed_tokens,
        telemetry=None,
    )
    score = 0.0
    if budget >= 0.0:
        score += 10.0 / (0.25 + budget)
    else:
        score -= min(4.0, 0.5 * abs(budget))

    if wclass == "interactive" and num_computed_tokens == 0:
        score += 3.0
    elif in_reasoning and generated_tokens < cfg.reasoning_demotion_tokens:
        score += 2.0
    elif wclass == "reasoning" and generated_tokens > 0 and not in_reasoning:
        score -= 0.5

    if prompt_tokens > 0 and cached_tokens > 0:
        score += 2.5 * (cached_tokens / prompt_tokens)

    score += 0.35 * age
    return (1, -score, arrival_time, request_id)
