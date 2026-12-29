"""KV reserves and request admission policies."""

from __future__ import annotations

from headroom.engine.policy_config import V2_POLICIES, HeadroomVLLMConfig
from headroom.engine.telemetry import OnlineEngineTelemetry


def dynamic_reserve_blocks(
    total_blocks: int,
    kv_usage: float,
    cfg: HeadroomVLLMConfig,
    telemetry: OnlineEngineTelemetry | None = None,
) -> int:
    """Compute KV block safety reserve from current occupancy (and live thrash pressure for v2)."""
    if total_blocks <= 0 or cfg.policy not in (
        "nested_wait",
        "headroom_adaptive",
        *V2_POLICIES,
    ):
        return 0
    if cfg.policy == "nested_wait":
        if kv_usage >= 0.78:
            frac = min(0.25, cfg.base_reserve_frac * 1.5)
        elif kv_usage >= 0.50:
            frac = cfg.base_reserve_frac
        else:
            frac = 0.0
        return int(total_blocks * frac)

    if cfg.policy in V2_POLICIES:
        # Milder base reserve preserves batching headroom; boost only when recent preemptions occur.
        if kv_usage < 0.50:
            base = 0.0
        elif kv_usage < 0.78:
            base = cfg.base_reserve_frac * ((kv_usage - 0.50) / 0.28)
        elif kv_usage < 0.80:
            t = (kv_usage - 0.78) / 0.02
            base = cfg.base_reserve_frac + t * (cfg.v2_max_reserve_frac - cfg.base_reserve_frac)
        else:
            base = cfg.v2_max_reserve_frac
        pressure = telemetry.preempt_pressure if telemetry is not None else 0.0
        boost = cfg.v2_preempt_reserve_boost * min(1.0, pressure / 2.0) if kv_usage >= 0.50 else 0.0
        frac = min(0.25, base + boost)
        blocks = int(total_blocks * frac)
        if (
            cfg.policy in ("elastic_reserve", "adaptive_v3", "paced_decode_first")
            and pressure < 0.1
        ):
            return blocks // 2
        return blocks

    # headroom_adaptive (v1): continuous ramp from 0.50 -> 0.78 -> 0.80, capped at max_reserve_frac above 0.80
    if kv_usage < 0.50:
        frac = 0.0
    elif kv_usage < 0.78:
        frac = cfg.base_reserve_frac * ((kv_usage - 0.50) / 0.28)
    elif kv_usage < 0.80:
        t = (kv_usage - 0.78) / 0.02
        frac = cfg.base_reserve_frac + t * (cfg.max_reserve_frac - cfg.base_reserve_frac)
    else:
        frac = cfg.max_reserve_frac
    return int(total_blocks * frac)


def should_defer_admission(
    free_blocks: int,
    total_blocks: int,
    num_running: int,
    kv_usage: float,
    cfg: HeadroomVLLMConfig,
    telemetry: OnlineEngineTelemetry | None = None,
) -> bool:
    """Return True if new admissions should be deferred to protect KV headroom.

    Progress safeguard: NEVER defers when ``num_running == 0`` (prevents deadlock).
    """
    if num_running <= 0:
        return False
    reserve = dynamic_reserve_blocks(total_blocks, kv_usage, cfg, telemetry=telemetry)
    if reserve <= 0:
        return False
    return free_blocks <= reserve


def can_admit_request(
    prompt_blocks: int,
    free_blocks: int,
    total_blocks: int,
    num_running: int,
    kv_usage: float,
    cfg: HeadroomVLLMConfig,
    telemetry: OnlineEngineTelemetry | None = None,
) -> bool:
    """Per-request KV headroom admission check for ``nested_wait`` / ``headroom_adaptive*``.

    Always admits when ``num_running == 0`` to guarantee forward progress.
    """
    if num_running <= 0 or cfg.policy not in (
        "nested_wait",
        "headroom_adaptive",
        *V2_POLICIES,
    ):
        return True
    reserve = dynamic_reserve_blocks(total_blocks, kv_usage, cfg, telemetry=telemetry)
    if cfg.policy == "guarded_v4_page":
        return max(1, prompt_blocks) + num_running <= free_blocks
    if cfg.policy == "guarded_v4_hybrid":
        reserve = max(num_running, reserve)
    needed = max(1, prompt_blocks) + 1
    return needed <= max(0, free_blocks - reserve)
