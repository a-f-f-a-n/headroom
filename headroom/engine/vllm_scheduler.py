"""Headroom iteration-level scheduler integration for vLLM V1 (v0.35.0).

Separates pure-Python decision logic (unit-testable on CPU with no ``vllm``
installed) from the thin ``HeadroomVLLMScheduler`` subclass loaded inside vLLM's
EngineCore via ``scheduler_cls="headroom.engine.vllm_scheduler.HeadroomVLLMScheduler"``.

Key design:
- Does NOT reimplement vLLM's KV block tables, prefix-cache refcounts, or
  ``SchedulerOutput`` construction.
- Before ``super().schedule(throttle_prefills)``:
  1. Reorders ``self.waiting`` (via ``pop_request`` / ``add_request`` so
     ``TalliedRequestQueue`` accounting stays exact) using ``score_waiting_request``.
  2. Reorders ``self.running`` so the most-protected requests sit at index ``0``
     (scheduled first into the token budget) and the lowest-value preemption
     victim sits at index ``-1`` (popped first by vLLM's FCFS tail preemption).
  3. Enforces proactive KV headroom admission control by temporarily parking
     ``self.waiting`` entries when ``should_defer_admission`` is True
     (never when ``len(self.running) == 0`` to prevent deadlock).
- Overrides ``_preempt_request`` solely to emit structured preemption events
  (freed blocks, recomputed tokens, output progress, KV usage) to JSONL.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_VLLM_POLICIES = (
    "fcfs_instrumented",
    "nested_wait",
    "pascal_phase",
    "headroom_adaptive",
)


@dataclass
class HeadroomVLLMConfig:
    """Runtime configuration read from environment variables inside EngineCore."""

    policy: str = "headroom_adaptive"
    trace_path: str | None = None
    think_end_token_id: int | None = 151668
    base_reserve_frac: float = 0.08
    max_reserve_frac: float = 0.20
    starvation_threshold_s: float = 6.0
    reasoning_demotion_tokens: int = 512
    est_prefill_tok_s: float = 4000.0
    est_decode_tok_s: float = 100.0
    uncertainty_margin: float = 1.15
    trace_step_interval: int = 5

    @classmethod
    def from_env(cls) -> HeadroomVLLMConfig:
        policy = os.environ.get("HEADROOM_VLLM_POLICY", "headroom_adaptive").strip()
        if policy not in SUPPORTED_VLLM_POLICIES:
            raise ValueError(
                f"Unknown HEADROOM_VLLM_POLICY={policy!r}. Expected one of {SUPPORTED_VLLM_POLICIES}."
            )
        think_raw = os.environ.get("HEADROOM_VLLM_THINK_END_TOKEN_ID", "151668").strip()
        think_id = int(think_raw) if think_raw and think_raw.lower() != "none" else None
        return cls(
            policy=policy,
            trace_path=os.environ.get("HEADROOM_VLLM_TRACE_PATH") or None,
            think_end_token_id=think_id,
            base_reserve_frac=float(os.environ.get("HEADROOM_VLLM_BASE_RESERVE_FRAC", "0.08")),
            max_reserve_frac=float(os.environ.get("HEADROOM_VLLM_MAX_RESERVE_FRAC", "0.20")),
            starvation_threshold_s=float(os.environ.get("HEADROOM_VLLM_STARVATION_S", "6.0")),
            reasoning_demotion_tokens=int(os.environ.get("HEADROOM_VLLM_REASONING_CAP", "512")),
            est_prefill_tok_s=float(os.environ.get("HEADROOM_VLLM_EST_PREFILL_TOK_S", "4000.0")),
            est_decode_tok_s=float(os.environ.get("HEADROOM_VLLM_EST_DECODE_TOK_S", "100.0")),
            uncertainty_margin=float(os.environ.get("HEADROOM_VLLM_UNCERTAINTY_MARGIN", "1.15")),
            trace_step_interval=int(os.environ.get("HEADROOM_VLLM_TRACE_INTERVAL", "5")),
        )


def infer_class_and_slo(request_id: str) -> tuple[str, float]:
    """Infer workload class and E2E SLO target from request_id prefix (non-oracle)."""
    if request_id.startswith("int-"):
        return ("interactive", 5.0)
    if request_id.startswith("rea-"):
        return ("reasoning", 28.0)
    if request_id.startswith("pfx-"):
        return ("shared_prefix", 7.0)
    if request_id.startswith("lng-"):
        return ("long_context", 22.0)
    return ("interactive", 10.0)


def _est_output_tokens(wclass: str, generated_tokens: int) -> float:
    prior = {
        "interactive": 64.0,
        "reasoning": 450.0,
        "shared_prefix": 64.0,
        "long_context": 220.0,
    }.get(wclass, 128.0)
    if generated_tokens >= prior:
        return float(max(32.0, 0.5 * generated_tokens))
    return float(max(8.0, prior - generated_tokens))


def dynamic_reserve_blocks(total_blocks: int, kv_usage: float, cfg: HeadroomVLLMConfig) -> int:
    """Compute KV block safety reserve from current occupancy."""
    if total_blocks <= 0 or cfg.policy not in ("nested_wait", "headroom_adaptive"):
        return 0
    if cfg.policy == "nested_wait":
        if kv_usage >= 0.78:
            frac = min(0.25, cfg.base_reserve_frac * 1.5)
        elif kv_usage >= 0.50:
            frac = cfg.base_reserve_frac
        else:
            frac = 0.0
        return int(total_blocks * frac)

    # headroom_adaptive: smooth ramp from 0.50 -> 0.80, capped at max_reserve_frac above 0.80
    if kv_usage < 0.50:
        frac = 0.0
    elif kv_usage < 0.80:
        frac = cfg.base_reserve_frac * ((kv_usage - 0.50) / 0.30)
    else:
        frac = cfg.max_reserve_frac
    return int(total_blocks * frac)


def should_defer_admission(
    free_blocks: int,
    total_blocks: int,
    num_running: int,
    kv_usage: float,
    cfg: HeadroomVLLMConfig,
) -> bool:
    """Return True if new admissions should be deferred to protect KV headroom.

    Progress safeguard: NEVER defers when ``num_running == 0`` (prevents deadlock).
    """
    if num_running <= 0:
        return False
    reserve = dynamic_reserve_blocks(total_blocks, kv_usage, cfg)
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
) -> bool:
    """Per-request KV headroom admission check for ``nested_wait`` / ``headroom_adaptive``.

    Always admits when ``num_running == 0`` to guarantee forward progress.
    """
    if num_running <= 0 or cfg.policy not in ("nested_wait", "headroom_adaptive"):
        return True
    reserve = dynamic_reserve_blocks(total_blocks, kv_usage, cfg)
    needed = max(1, prompt_blocks) + 1
    return needed <= max(0, free_blocks - reserve)


def _latency_budget_s(
    request_id: str,
    arrival_time: float,
    prompt_tokens: int,
    cached_tokens: int,
    generated_tokens: int,
    now_s: float,
    cfg: HeadroomVLLMConfig,
) -> float:
    wclass, e2e_slo_s = infer_class_and_slo(request_id)
    elapsed = max(0.0, now_s - arrival_time)
    uncached = max(0, prompt_tokens - cached_tokens)
    est_rem = (
        uncached / max(1.0, cfg.est_prefill_tok_s)
        + _est_output_tokens(wclass, generated_tokens) / max(1.0, cfg.est_decode_tok_s)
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

    # headroom_adaptive
    age = max(0.0, now_s - arrival_time)
    if age >= cfg.starvation_threshold_s:
        return (0, -age, arrival_time, request_id)

    wclass, _ = infer_class_and_slo(request_id)
    budget = _latency_budget_s(
        request_id, arrival_time, prompt_tokens, cached_tokens, generated_tokens, now_s, cfg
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


def victim_eviction_score(info: dict[str, Any], now_s: float, cfg: HeadroomVLLMConfig) -> tuple[Any, ...]:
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
    progress_penalty = (1.0 + 0.015 * (prompt_toks + gen)) * (2.5 ** preempts)
    phase_protect = 1.6 if (in_rea and gen < cfg.reasoning_demotion_tokens) else 1.0
    budget = _latency_budget_s(
        rid,
        arr,
        prompt_toks,
        int(info.get("cached_tokens", 0)),
        gen,
        now_s,
        cfg,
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
) -> int:
    """Return index into ``running_infos`` to preempt when KV blocks run low."""
    if not running_infos:
        raise ValueError("running_infos must be non-empty")
    if len(running_infos) == 1 or cfg.policy == "fcfs_instrumented":
        return len(running_infos) - 1
    return max(
        range(len(running_infos)),
        key=lambda i: victim_eviction_score(running_infos[i], now_s, cfg),
    )


class _JsonlTraceLogger:
    """Append-safe JSONL trace writer for inside vLLM EngineCore."""

    def __init__(self, path: str | None) -> None:
        self.path = Path(path) if path else None
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")

    def log(self, event: str, **fields: Any) -> None:
        if self._fh is None:
            return
        self._fh.write(json.dumps({"event": event, **fields}, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


# Conditional vLLM subclass — CPU tests import the decision logic above cleanly.
try:
    from vllm.v1.core.sched.scheduler import Scheduler as _BaseVLLMScheduler
except Exception:  # pragma: no cover - CPU dev environment without vLLM installed
    _BaseVLLMScheduler = None


if _BaseVLLMScheduler is not None:  # pragma: no cover - exercised on real GPU

    class HeadroomVLLMScheduler(_BaseVLLMScheduler):  # type: ignore[misc,valid-type]
        """Thin iteration-level wrapper over vLLM 0.35.0 V1 Scheduler."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._hr_cfg = HeadroomVLLMConfig.from_env()
            self._hr_trace = _JsonlTraceLogger(self._hr_cfg.trace_path)
            self._hr_step = 0
            self._hr_t0 = time.monotonic()
            self._hr_seen_admits: set[str] = set()
            self._hr_total_blocks = int(getattr(self.cache_config, "num_gpu_blocks", 0) or 0)
            self._hr_block_size = int(getattr(self.cache_config, "block_size", 16) or 16)
            self._hr_trace.log(
                "init",
                time_s=0.0,
                policy=self._hr_cfg.policy,
                total_blocks=self._hr_total_blocks,
                block_size=self._hr_block_size,
            )

        def _hr_kv_state(self) -> tuple[float, int, int]:
            total = self._hr_total_blocks or int(getattr(self.cache_config, "num_gpu_blocks", 0) or 0)
            try:
                usage = float(self.kv_cache_manager.usage)
            except Exception:
                usage = 0.0
            pool = getattr(self.kv_cache_manager, "block_pool", None)
            if pool is not None and hasattr(pool, "get_num_free_blocks"):
                try:
                    free = int(pool.get_num_free_blocks())
                except Exception:
                    free = max(0, int(round(total * (1.0 - usage))))
            else:
                free = max(0, int(round(total * (1.0 - usage))))
            return usage, free, total

        def _hr_in_reasoning(self, req: Any) -> bool:
            rid = str(getattr(req, "request_id", ""))
            if not rid.startswith("rea-"):
                return False
            think_end = self._hr_cfg.think_end_token_id
            out_ids = getattr(req, "output_token_ids", None) or ()
            if think_end is None:
                return len(out_ids) > 0
            return think_end not in out_ids

        def _hr_cached_tokens(self, req: Any) -> int:
            try:
                if hasattr(self.kv_cache_manager, "get_num_cached_tokens"):
                    return int(self.kv_cache_manager.get_num_cached_tokens(req))
            except Exception:
                pass
            return 0

        def _hr_req_info(self, req: Any) -> dict[str, Any]:
            n_prompt = int(getattr(req, "num_prompt_tokens", 0) or len(getattr(req, "prompt_token_ids", ()) or ()))
            n_comp = int(getattr(req, "num_computed_tokens", 0) or 0)
            n_out = int(getattr(req, "num_output_tokens", 0) or len(getattr(req, "output_token_ids", ()) or ()))
            return {
                "request_id": str(getattr(req, "request_id", "")),
                "arrival_time": float(getattr(req, "arrival_time", time.time())),
                "prompt_tokens": max(1, n_prompt),
                "cached_tokens": self._hr_cached_tokens(req),
                "num_output_tokens": n_out,
                "num_computed_tokens": n_comp,
                "num_preemptions": int(getattr(req, "num_preemptions", 0) or 0),
                "kv_blocks": max(1, math.ceil(max(1, n_comp) / max(1, self._hr_block_size))),
                "in_reasoning": self._hr_in_reasoning(req),
            }

        def _preempt_request(
            self, request: Any, timestamp: float, drop_stale_output: bool = False
        ) -> None:
            usage, _free, total = self._hr_kv_state()
            n_comp = int(getattr(request, "num_computed_tokens", 0) or 0)
            n_out = int(getattr(request, "num_output_tokens", 0) or len(getattr(request, "output_token_ids", ()) or ()))
            freed_blocks = math.ceil(n_comp / max(1, self._hr_block_size))
            self._hr_trace.log(
                "preempt",
                time_s=round(time.monotonic() - self._hr_t0, 6),
                request_id=str(getattr(request, "request_id", "")),
                policy=self._hr_cfg.policy,
                freed_blocks=freed_blocks,
                recomputed_tokens=n_comp,
                num_output_tokens=n_out,
                kv_usage=round(usage, 4),
                total_blocks=total,
            )
            super()._preempt_request(request, timestamp, drop_stale_output=drop_stale_output)

        def schedule(self, throttle_prefills: bool = False) -> Any:
            t_sched = time.perf_counter()
            self._hr_step += 1
            now_wall = time.time()
            usage, free_blocks, total_blocks = self._hr_kv_state()
            parked: list[Any] = []
            defer_flag = False

            if self._hr_cfg.policy != "fcfs_instrumented":
                # 1. Drain and sort waiting queue via public queue methods (TalliedRequestQueue-safe).
                if len(self.waiting) > 0:
                    items: list[Any] = []
                    while len(self.waiting) > 0:
                        items.append(self.waiting.pop_request())
                    scored = []
                    for r in items:
                        info = self._hr_req_info(r)
                        key = score_waiting_request(
                            request_id=info["request_id"],
                            arrival_time=info["arrival_time"],
                            prompt_tokens=info["prompt_tokens"],
                            cached_tokens=info["cached_tokens"],
                            generated_tokens=info["num_output_tokens"],
                            num_computed_tokens=info["num_computed_tokens"],
                            in_reasoning=info["in_reasoning"],
                            kv_usage=usage,
                            now_s=now_wall,
                            cfg=self._hr_cfg,
                        )
                        scored.append((key, r))
                    scored.sort(key=lambda pair: pair[0])
                    ordered_waiting = [r for _, r in scored]

                    # 2. Per-request KV-headroom admission: let small requests enter while
                    # parking large prompts that would exceed headroom reserve.
                    rem_free = free_blocks
                    running_cnt = len(self.running)
                    for r in ordered_waiting:
                        info = self._hr_req_info(r)
                        uncached = max(1, info["prompt_tokens"] - info["cached_tokens"])
                        prompt_blocks = math.ceil(uncached / max(1, self._hr_block_size))
                        if can_admit_request(
                            prompt_blocks=prompt_blocks,
                            free_blocks=rem_free,
                            total_blocks=total_blocks,
                            num_running=running_cnt,
                            kv_usage=usage,
                            cfg=self._hr_cfg,
                        ):
                            self.waiting.add_request(r)
                            rem_free = max(0, rem_free - prompt_blocks)
                            running_cnt += 1
                        else:
                            parked.append(r)
                            defer_flag = True

                # 3. Order running queue: most-protected at index 0, best preemption victim at tail (-1).
                if len(self.running) > 1:
                    self.running.sort(
                        key=lambda r: victim_eviction_score(
                            self._hr_req_info(r), now_wall, self._hr_cfg
                        )
                    )

            sched_overhead_s = time.perf_counter() - t_sched

            try:
                output = super().schedule(throttle_prefills=throttle_prefills)
            finally:
                # Restore parked requests to the back of waiting (keeping newly preempted reqs ahead).
                if parked:
                    for r in parked:
                        self.waiting.add_request(r)

            # Log newly admitted requests and cache hits.
            new_reqs = getattr(output, "scheduled_new_reqs", None) or ()
            for nr in new_reqs:
                rid = str(getattr(nr, "req_id", getattr(nr, "request_id", "")))
                if rid and rid not in self._hr_seen_admits:
                    self._hr_seen_admits.add(rid)
                    cached_t = 0
                    req_obj = self.requests.get(rid) if hasattr(self, "requests") else None
                    if req_obj is not None:
                        cached_t = self._hr_cached_tokens(req_obj)
                    self._hr_trace.log(
                        "admit",
                        time_s=round(time.monotonic() - self._hr_t0, 6),
                        request_id=rid,
                        policy=self._hr_cfg.policy,
                        cached_tokens=cached_t,
                    )

            # Periodic step telemetry.
            if self._hr_step == 1 or self._hr_step % max(1, self._hr_cfg.trace_step_interval) == 0:
                usage_after, free_after, total_after = self._hr_kv_state()
                self._hr_trace.log(
                    "step",
                    time_s=round(time.monotonic() - self._hr_t0, 6),
                    step=self._hr_step,
                    policy=self._hr_cfg.policy,
                    num_running=len(self.running),
                    num_waiting=len(self.waiting),
                    free_blocks=free_after,
                    total_blocks=total_after,
                    kv_usage=round(usage_after, 4),
                    deferred_admission=defer_flag,
                    overhead_s=round(sched_overhead_s, 6),
                )

            return output

        def shutdown(self) -> None:
            self._hr_trace.close()
            if hasattr(super(), "shutdown"):
                super().shutdown()
