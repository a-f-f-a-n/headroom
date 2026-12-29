"""Running order and eviction candidates."""

from __future__ import annotations

from typing import Any

from headroom.engine.forecast import release_cost
from headroom.engine.ordering import _latency_budget_s
from headroom.engine.policy_config import GUARDED, V2_POLICIES, HeadroomVLLMConfig
from headroom.engine.telemetry import OnlineEngineTelemetry, infer_class_and_slo


def victim_eviction_score(
    info: dict[str, Any],
    now_s: float,
    cfg: HeadroomVLLMConfig,
    telemetry: OnlineEngineTelemetry | None = None,
) -> tuple[Any, ...]:
    """Higher score = better candidate to preempt (placed at tail of ``self.running``)."""
    rid = str(info["request_id"])
    arr = float(info.get("arrival_time", 0.0))
    if cfg.policy == "fcfs_instrumented":
        return (arr, rid)

    kv_blocks = max(1, int(info.get("kv_blocks", 1)))
    gen = int(info.get("num_output_tokens", 0))
    if cfg.policy == "nested_wait":
        return (kv_blocks / (1.0 + 0.05 * gen), arr, rid)

    in_rea = bool(info.get("in_reasoning", False))
    if cfg.policy == "pascal_phase":
        hi = in_rea and gen < cfg.reasoning_demotion_tokens
        return (0 if hi else 1, kv_blocks, arr, rid)

    preempts = int(info.get("num_preemptions", 0))
    prompt_toks = int(info.get("prompt_tokens", 1))
    n_comp = int(info.get("num_computed_tokens", 0))
    if cfg.policy in GUARDED and telemetry is not None:
        remaining = telemetry.forecast.remaining(infer_class_and_slo(rid)[0], gen)
        return (
            release_cost(
                kv_blocks, n_comp, info.get("cached_tokens", 0), remaining, preempts, in_rea
            ),
            arr,
            rid,
        )
    progress_penalty = (1.0 + 0.015 * (prompt_toks + gen)) * (2.5**preempts)
    phase_protect = 1.6 if (in_rea and gen < cfg.reasoning_demotion_tokens) else 1.0
    budget = _latency_budget_s(
        rid,
        arr,
        prompt_toks,
        int(info.get("cached_tokens", 0)),
        gen,
        now_s,
        cfg,
        num_computed_tokens=n_comp,
        telemetry=telemetry if cfg.policy in V2_POLICIES else None,
    )
    budget_bonus = 1.0
    if budget < -0.5:
        budget_bonus = 1.4
    elif budget > 2.0:
        budget_bonus = 1.25
    return ((kv_blocks * budget_bonus) / (progress_penalty * phase_protect), arr, rid)


def select_victim_index(
    running_infos: list[dict[str, Any]],
    now_s: float,
    cfg: HeadroomVLLMConfig,
    telemetry: OnlineEngineTelemetry | None = None,
) -> int:
    """Return index into ``running_infos`` to preempt when KV blocks run low."""
    if not running_infos:
        raise ValueError("running_infos must be non-empty")
    if len(running_infos) == 1 or cfg.policy == "fcfs_instrumented":
        return len(running_infos) - 1
    return max(
        range(len(running_infos)),
        key=lambda i: victim_eviction_score(running_infos[i], now_s, cfg, telemetry=telemetry),
    )
