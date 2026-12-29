"""KV reserves and request admission policies."""

from __future__ import annotations

from math import ceil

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


def protection(candidates, now, capacity_tokens, fraction, mode):
    """During the final quarter of the age limit, progressively restrict backfill.

    A fully due request always takes priority over one still in the ramp.
    Return the protected request and the fraction of its demand to withhold.
    """
    if mode == "off":
        return None, 0.0
    candidates = list(candidates)
    due = oldest_due(candidates, now, capacity_tokens, fraction)
    if due is not None or mode == "hard":
        return due, float(due is not None)
    oldest = None
    weight = 0.0
    earliest = float("inf")
    for request, arrival, tokens, slo in candidates:
        limit = max(2.5, fraction * slo)
        progress = (now - arrival) / limit
        if tokens <= capacity_tokens and arrival < earliest and progress > 0.75:
            earliest, oldest, weight = arrival, request, min(1.0, 4 * progress - 3)
    return oldest, weight


def oldest_due(candidates, now, capacity_tokens, fraction):
    """Return the oldest aged request whose actual context can fit an empty pool.

    Candidates supply (request, arrival seconds, context tokens, end-to-end SLO).
    Forecast growth is deliberately excluded from this physical feasibility test.
    """
    eligible = (
        (arrival, req)
        for req, arrival, tokens, slo in candidates
        if tokens <= capacity_tokens and now - arrival >= max(2.5, fraction * slo)
    )
    return min(eligible, key=lambda pair: pair[0], default=(None, None))[1]


def partition_waiting(candidates, free, total, running, usage, cfg, live, now, block_size):
    """Partition scored (request, estimated blocks) pairs before native scheduling."""
    live.blocked_for_age = False
    protected = None
    if cfg.policy == "guarded_v4_table":
        protected, weight = protection(
            (
                (
                    r,
                    r.arrival_time,
                    r.num_prompt_tokens + r.num_output_tokens,
                    live.service(r.request_id).e2e_slo_s,
                )
                for r, _ in candidates
            ),
            now,
            total * block_size,
            cfg.starvation_slo_frac,
            cfg.admission_mode,
        )
        if cfg.admission_mode != "off" and not running and total:
            # The idle-engine escape hatch hands the first job to vLLM even
            # when its forecast exceeds capacity. Prefer a job that can fit.
            candidates = sorted(
                candidates,
                key=lambda pair: (
                    pair[0].num_prompt_tokens + pair[0].num_output_tokens > total * block_size
                ),
            )
        if protected is not None:
            # Relative age ordering can put a newer short-deadline request first.
            candidates = sorted(candidates, key=lambda pair: pair[0] is not protected)

    admitted, parked = [], []
    for r, blocks in candidates:
        if can_admit_request(blocks, free, total, running + len(admitted), usage, cfg, live):
            admitted.append(r)
            free = max(0, free - blocks)
        elif r is protected:
            if weight < 1:
                # Bookkeeping only. Existing decoders can still use these blocks.
                free = max(0, free - ceil(weight * blocks))
                parked.append(r)
                continue
            live.blocked_for_age = True
            # The protected request is first. Let running jobs drain and retry
            # the whole waiting queue next step, including after cancellation.
            return [], [req for req, _ in candidates]
        else:
            parked.append(r)
    return admitted, parked
