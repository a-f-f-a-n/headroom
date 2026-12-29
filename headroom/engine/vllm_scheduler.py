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
from collections import deque
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

from headroom.engine.forecast import GrowthForecast, release_cost
from headroom.engine.step_cost import t4_cost

PACED = ("adaptive_v3", "paced_only", "paced_decode_first")
CALIBRATED = ("guarded_v4_table", "guarded_v4_online", "guarded_v4_page", "guarded_v4_hybrid")
GUARDED = ("guarded_v4", "guarded_v4_slack", *CALIBRATED)
V2_POLICIES = ("headroom_adaptive_v2", "elastic_reserve", *GUARDED, *PACED)

SUPPORTED_VLLM_POLICIES = (
    "fcfs_instrumented",
    "nested_wait",
    "pascal_phase",
    "headroom_adaptive",
    *V2_POLICIES,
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
    starvation_slo_frac: float = 0.55
    v2_max_reserve_frac: float = 0.14
    v2_preempt_reserve_boost: float = 0.06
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
            starvation_slo_frac=float(os.environ.get("HEADROOM_VLLM_STARVATION_SLO_FRAC", "0.55")),
            v2_max_reserve_frac=float(os.environ.get("HEADROOM_VLLM_V2_MAX_RESERVE_FRAC", "0.14")),
            v2_preempt_reserve_boost=float(
                os.environ.get("HEADROOM_VLLM_V2_PREEMPT_BOOST", "0.06")
            ),
            reasoning_demotion_tokens=int(os.environ.get("HEADROOM_VLLM_REASONING_CAP", "512")),
            est_prefill_tok_s=float(os.environ.get("HEADROOM_VLLM_EST_PREFILL_TOK_S", "4000.0")),
            est_decode_tok_s=float(os.environ.get("HEADROOM_VLLM_EST_DECODE_TOK_S", "100.0")),
            uncertainty_margin=float(os.environ.get("HEADROOM_VLLM_UNCERTAINTY_MARGIN", "1.15")),
            trace_step_interval=int(os.environ.get("HEADROOM_VLLM_TRACE_INTERVAL", "5")),
        )


class OnlineEngineTelemetry:
    """Online, non-oracle EWMA estimates of engine speed, output lengths, and thrash pressure."""

    def __init__(
        self,
        ewma_decode_tok_s: float = 60.0,
        ewma_prefill_tok_s: float = 3500.0,
        decode_alpha: float = 0.10,
        prefill_alpha: float = 0.15,
        output_alpha: float = 0.25,
    ) -> None:
        self.ewma_decode_tok_s = float(ewma_decode_tok_s)
        self.ewma_prefill_tok_s = float(ewma_prefill_tok_s)
        self.decode_alpha = float(decode_alpha)
        self.prefill_alpha = float(prefill_alpha)
        self.output_alpha = float(output_alpha)
        self.class_output_ewma: dict[str, float] = {
            "interactive": 64.0,
            "reasoning": 450.0,
            "shared_prefix": 64.0,
            "long_context": 220.0,
        }
        self.preempt_pressure: float = 0.0
        self.steps_observed: int = 0
        self.forecast = GrowthForecast()

    def observe_step(
        self,
        dt_s: float,
        num_prefill_tokens: int,
        num_decode_reqs: int,
        num_preemptions: int = 0,
    ) -> None:
        """Update live per-request decode speed, prefill speed, and preemption pressure."""
        self.preempt_pressure *= 0.985
        if num_preemptions > 0:
            self.preempt_pressure = min(3.0, self.preempt_pressure + float(num_preemptions))

        if dt_s <= 1e-4 or dt_s > 5.0:
            return
        self.steps_observed += 1

        # Pure-decode steps give clean per-request effective decode throughput (1 / step_dt).
        if num_decode_reqs > 0 and num_prefill_tokens == 0:
            inst_decode = max(5.0, min(250.0, 1.0 / dt_s))
            self.ewma_decode_tok_s = (
                1.0 - self.decode_alpha
            ) * self.ewma_decode_tok_s + self.decode_alpha * inst_decode
        elif num_prefill_tokens >= 64:
            # Prefill-dominated or mixed step: update prefill speed estimate conservatively.
            est_decode_overhead = 0.0
            if num_decode_reqs > 0:
                est_decode_overhead = min(0.5 * dt_s, 1.0 / max(5.0, self.ewma_decode_tok_s))
            eff_prefill_dt = max(1e-4, dt_s - est_decode_overhead)
            inst_prefill = max(500.0, min(25000.0, num_prefill_tokens / eff_prefill_dt))
            self.ewma_prefill_tok_s = (
                1.0 - self.prefill_alpha
            ) * self.ewma_prefill_tok_s + self.prefill_alpha * inst_prefill

    def observe_completion(self, request_id: str, output_tokens: int) -> None:
        """Update per-class output-length EWMA after a request completes."""
        if output_tokens <= 0:
            return
        wclass, _ = infer_class_and_slo(request_id)
        self.forecast.observe(wclass, output_tokens)
        prev = self.class_output_ewma.get(wclass, float(output_tokens))
        self.class_output_ewma[wclass] = (
            1.0 - self.output_alpha
        ) * prev + self.output_alpha * float(output_tokens)

    def estimate_remaining_output(self, request_id: str, generated_tokens: int) -> float:
        wclass, _ = infer_class_and_slo(request_id)
        prior = self.class_output_ewma.get(wclass, 128.0)
        if generated_tokens >= prior:
            return float(max(32.0, 0.5 * generated_tokens))
        return float(max(8.0, prior - generated_tokens))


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


def prepare_running(running, policy):
    """Snapshot eligible decoders before native scheduling changes computed counts."""
    def prompt_left(req):
        return req.num_computed_tokens < req.num_prompt_tokens

    if policy in ("paced_decode_first", *GUARDED):
        running.sort(key=prompt_left)
    return [r.request_id for r in running if not prompt_left(r)]


def prompt_deadlines(running, waiting, cached, wall_s):
    """Return remaining prompt work and milliseconds to first token in native order."""
    for req in chain(running, waiting):
        key = req.request_id
        if req.num_output_tokens:
            continue
        tokens = req.num_prompt_tokens - max(req.num_computed_tokens, cached.get(str(key), 0))
        if tokens > 0:
            cls = infer_class_and_slo(str(key))[0]
            target = {"long_context": 2500, "reasoning": 1500, "shared_prefix": 1000}.get(cls, 600)
            yield tokens, target - 1000 * max(0, wall_s - req.arrival_time)


class PaceGuard:
    """Synchronous T4/Qwen3-0.6B controller using only observed service and queue state."""

    prompt_ms = 0.1897

    def __init__(self):
        self._streams = {}
        self.mode = "idle"
        self._errors = deque(maxlen=32)
        self._last = None
        self._now = None
        self.margin_ms = 4.0
        self.extra_tokens = 0

    def _observe(self, now_s, ready):
        if self._now is not None and now_s - self._now > 1:
            self._errors.clear()
            self.margin_ms = 4.0
            self._last = None
        if self._last is None:
            return
        start, predicted, served = self._last
        self._last = None
        dt = 1000 * (now_s - start)
        if dt > 0 and not served.isdisjoint(ready):
            self._errors.append(dt - predicted)
            if len(self._errors) >= 8:
                q = sorted(self._errors)[math.ceil(0.75 * len(self._errors)) - 1]
                self.margin_ms = min(8.0, max(2.0, q))

    def _lookahead(self, prompts, normal, expanded):
        # Compare two sustained chunk sizes for each prompt in service order.
        # Execute only one turn, then refresh the forecast and earned credit.
        total = 0
        for tokens, remaining_ms in prompts:
            total += tokens
            if total <= normal:
                continue
            turns = math.ceil(total / normal)
            finish_ms = turns * (self._fixed + self.margin_ms) + total * self.prompt_ms
            if math.ceil(total / expanded) < turns and finish_ms * 2 >= remaining_ms:
                return expanded
        return normal

    def limit(self, ready, now_s, ceiling, kv_usage, prompts=(), targets_ms=None):
        self._observe(now_s, ready)
        self.extra_tokens = 0
        self._streams = {key: self._streams.get(key, (now_s, 0)) for key in ready}
        self._now = now_s
        self.mode = "idle"
        if not ready:
            return ceiling
        allowance = available = math.inf
        for key, (start, grants) in self._streams.items():
            cls = infer_class_and_slo(str(key))[0]
            target = 60 if cls in ("long_context", "reasoning") else 50
            if targets_ms is not None:
                target = targets_ms[key]
            credit = grants * target - (now_s - start) * 1000
            allowance = min(allowance, target + max(-12, min(30, credit / 4)))
            available = min(available, target + credit)
        # T4 fit in experiments/regression/calibration.csv. The extra work
        # must fit the full next-step allowance of every active stream.
        self._fixed = 6.9314 + 6.0149 + 1.2597 * len(ready) + 6.9307 * kv_usage
        overhead = self._fixed + self.margin_ms
        normal = max(64, int((allowance - overhead) / self.prompt_ms))
        self.mode = "pressure" if kv_usage >= .78 else "mixed"
        # Under light traffic spend accumulated credit on the first prompt.
        # Never borrow from a stream that has just started or is in debt.
        light = len(ready) <= 2 and kv_usage < .5 and available >= 100
        if light:
            self.mode = "light"
        expanded = min(
            normal + (256 if light else 32), int((available - overhead) / self.prompt_ms), ceiling - len(ready)
        )
        if expanded > normal:
            if light:
                first = next(iter(prompts), None)
                if first:
                    self.extra_tokens = max(0, min(expanded,first[0])-normal)
            else:
                self.extra_tokens = self._lookahead(prompts, normal, expanded) - normal
        return min(ceiling, len(ready) + normal + self.extra_tokens)

    def record(self, allocations):
        served = set()
        for key, (start, grants) in self._streams.items():
            if allocations.get(key, 0):
                self._streams[key] = (start, grants + 1)
                served.add(key)
        prompt = sum(n for k, n in allocations.items() if k not in self._streams)
        if prompt and served and len(served) == len(self._streams):
            self._last = (self._now, self._fixed + prompt * self.prompt_ms, served)


class SlackGuard(PaceGuard):
    """V4 option. Charge a projected mixed turn against each stream's accrued time."""

    def __init__(self, cap=640, debt_ms=10.0, release_ms=15.0):
        super().__init__()
        if cap < 1 or debt_ms < 0 or release_ms <= 0:
            raise ValueError("Invalid slack guard settings")
        self.cap = cap
        self.debt_ms = debt_ms
        self.release_ms = release_ms
        self.tight = False

    def limit(self, ready, now_s, ceiling, kv_usage, prompts=(), targets_ms=None):
        # Keep v4's error feedback and grant clock, but make the gate independently.
        super().limit(ready, now_s, ceiling, kv_usage, (), targets_ms)
        work = min(ceiling - len(ready), sum(p for p, _ in prompts))
        if not ready or work <= 0:
            self.tight = False
            self.mode = "idle"
            return ceiling
        projected = self._fixed + self.margin_ms + work * self.prompt_ms
        slack = credit = math.inf
        for key, (start, grants) in self._streams.items():
            target = (targets_ms[key] if targets_ms is not None else
                60 if infer_class_and_slo(str(key))[0] in ("long_context","reasoning") else 50)
            earned = grants * target - 1000*(now_s-start)
            credit = min(credit, earned)
            slack = min(slack, earned + target - projected)
        self.tight = slack < (self.release_ms if self.tight else 0)
        if not self.tight:
            self.mode = "open"
            return ceiling
        self.mode = "recover" if credit < -self.debt_ms else "tight"
        return min(ceiling,len(ready)+(0 if self.mode=="recover" else self.cap))


class CalibratedGuard(PaceGuard):
    """Use the tightest decoder's accrued credit for one synchronous mixed turn."""

    def __init__(self, online=True, fraction=1.0, buffer_ms=0.0):
        super().__init__()
        if not 0 < fraction <= 1 or buffer_ms < 0:
            raise ValueError("Invalid decode credit settings")
        self.fraction = fraction
        self.buffer_ms = buffer_ms
        self.cost = t4_cost()
        self.online = online
        self.margin_ms = 0.0

    def limit(self, ready, now_s, ceiling, kv_usage, prompts=(), targets_ms=None):
        # Only a continuous stream makes the previous grant-to-grant gap meaningful.
        if self._now is not None and now_s - self._now > 1:
            self.margin_ms = 0.0
            self._last = None
        if self._last is not None:
            start, prediction, served = self._last
            dt = (now_s - start) * 1000
            if 0 < dt <= 1000 and not served.isdisjoint(ready):
                error = min(35.0, max(-12.0, dt - prediction))
                self.margin_ms += 0.2 * (error - self.margin_ms)
            self._last = None
        self._now = now_s
        self._streams = {key: self._streams.get(key, (now_s, 0)) for key in ready}
        self._usage = kv_usage
        self.mode = "idle"
        if not ready:
            return ceiling
        maximum = min(ceiling - len(ready), sum(n for n, _ in prompts))
        if maximum <= 0:
            return ceiling
        allowance = math.inf
        for key, (start, grants) in self._streams.items():
            if targets_ms is not None:
                target = targets_ms[key]
            else:
                category = infer_class_and_slo(str(key))[0]
                target = 60 if category in ("long_context", "reasoning") else 50
            credit = grants * target - (now_s - start) * 1000
            allowance = min(allowance, target + min(credit * self.fraction, 2 * target) - self.buffer_ms)
        chunk = self.cost.budget(allowance - self.margin_ms, len(ready), kv_usage, maximum)
        self.mode = "mixed" if chunk else "recover"
        return len(ready) + chunk

    def record(self, allocations):
        served = set()
        for key, (start, grants) in self._streams.items():
            if allocations.get(key, 0):
                self._streams[key] = (start, grants + 1)
                served.add(key)
        prompt = sum(n for k, n in allocations.items() if k not in self._streams)
        if self.online and prompt and served and len(served) == len(self._streams):
            self._last = (self._now, self.cost.predict(prompt, len(served), self._usage), served)


def guard_for(policy):
    if policy in CALIBRATED:
        return CalibratedGuard(online=policy != "guarded_v4_table")
    return SlackGuard(560, 25) if policy == "guarded_v4_slack" else PaceGuard()


def paced_limit(running, telemetry, ceiling):
    """Reserve one slot per live decode and approximate residual prefill time."""
    targets = [
        0.06 if infer_class_and_slo(str(r.request_id))[0] in ("reasoning", "long_context") else 0.05
        for r in running
        if r.num_computed_tokens >= r.num_prompt_tokens
    ]
    if not targets:
        return ceiling
    slack = min(targets) - 1 / telemetry.ewma_decode_tok_s
    return min(ceiling, len(targets) + max(1, int(slack * telemetry.ewma_prefill_tok_s)))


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
        if cfg.policy in ("elastic_reserve", "adaptive_v3", "paced_decode_first") and pressure < 0.1:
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

        if cfg.policy in GUARDED and wclass=="reasoning" and (not generated_tokens or in_reasoning):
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
        remaining = telemetry.forecast.remaining(infer_class_and_slo(rid)[0],gen)
        return (release_cost(kv_blocks,n_comp,info.get("cached_tokens",0),remaining,preempts,in_rea),arr,rid)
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
        self._fh.write(
            json.dumps({"event": event, "monotonic_s": time.monotonic(), **fields}, default=str)
            + "\n"
        )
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
            self._hr_guard = guard_for(self._hr_cfg.policy)
            self._hr_step = 0
            self._hr_t0 = time.monotonic()
            self._hr_seen_admits: set[str] = set()
            self._hr_admit_cached_tokens: dict[str, int] = {}
            self._hr_req_out_tokens: dict[str, int] = {}
            self._hr_telemetry = OnlineEngineTelemetry(
                ewma_decode_tok_s=60.0,
                ewma_prefill_tok_s=self._hr_cfg.est_prefill_tok_s,
            )
            self._hr_prev_step_ts: float | None = None
            self._hr_prev_prefill_toks: int = 0
            self._hr_prev_decode_reqs: int = 0
            self._hr_pending_preemptions: int = 0
            self._hr_prefix_caching_enabled = bool(
                getattr(self.cache_config, "enable_prefix_caching", False)
            )
            self._hr_total_blocks = int(getattr(self.cache_config, "num_gpu_blocks", 0) or 0)
            self._hr_block_size = int(getattr(self.cache_config, "block_size", 16) or 16)
            self._hr_trace.log(
                "init",
                time_s=0.0,
                policy=self._hr_cfg.policy,
                total_blocks=self._hr_total_blocks,
                block_size=self._hr_block_size,
                enable_prefix_caching=self._hr_prefix_caching_enabled,
            )

        def _hr_kv_state(self) -> tuple[float, int, int]:
            total = self._hr_total_blocks or int(
                getattr(self.cache_config, "num_gpu_blocks", 0) or 0
            )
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
            """Return true prefix-cache hit tokens without reading newly allocated blocks."""
            if not self._hr_prefix_caching_enabled:
                return 0
            rid = str(getattr(req, "request_id", ""))
            if rid in self._hr_admit_cached_tokens:
                return self._hr_admit_cached_tokens[rid]
            n_comp = int(getattr(req, "num_computed_tokens", 0) or 0)
            if n_comp > 0:
                return 0
            try:
                if hasattr(self.kv_cache_manager, "get_computed_blocks"):
                    res = self.kv_cache_manager.get_computed_blocks(req)
                    if isinstance(res, tuple) and len(res) >= 2:
                        return max(0, int(res[1] or 0))
            except Exception:
                pass
            return 0

        def _hr_req_info(self, req: Any) -> dict[str, Any]:
            n_prompt = int(
                getattr(req, "num_prompt_tokens", 0)
                or len(getattr(req, "prompt_token_ids", ()) or ())
            )
            n_comp = int(getattr(req, "num_computed_tokens", 0) or 0)
            n_out = int(
                getattr(req, "num_output_tokens", 0)
                or len(getattr(req, "output_token_ids", ()) or ())
            )
            rid = str(getattr(req, "request_id", ""))
            if rid and n_out > 0 and not rid.startswith("warmup-"):
                self._hr_req_out_tokens[rid] = max(self._hr_req_out_tokens.get(rid, 0), n_out)
            cached_t = min(max(1, n_prompt), self._hr_cached_tokens(req))
            return {
                "request_id": rid,
                "arrival_time": float(getattr(req, "arrival_time", time.time())),
                "prompt_tokens": max(1, n_prompt),
                "cached_tokens": cached_t,
                "num_output_tokens": n_out,
                "num_computed_tokens": n_comp,
                "num_preemptions": int(getattr(req, "num_preemptions", 0) or 0),
                "kv_blocks": max(1, math.ceil(max(1, n_comp) / max(1, self._hr_block_size))),
                "in_reasoning": self._hr_in_reasoning(req),
            }

        def add_request(self, request: Any, *args: Any, **kwargs: Any) -> Any:
            result = super().add_request(request, *args, **kwargs)
            self._hr_trace.log("enqueue", request_id=str(request.request_id))
            return result

        def _preempt_request(
            self, request: Any, timestamp: float, drop_stale_output: bool = False
        ) -> None:
            usage, _free, total = self._hr_kv_state()
            n_comp = int(getattr(request, "num_computed_tokens", 0) or 0)
            n_out = int(
                getattr(request, "num_output_tokens", 0)
                or len(getattr(request, "output_token_ids", ()) or ())
            )
            freed_blocks = math.ceil(n_comp / max(1, self._hr_block_size))
            rid = str(getattr(request, "request_id", ""))
            if not rid.startswith("warmup-"):
                self._hr_pending_preemptions += 1
            self._hr_trace.log(
                "preempt",
                time_s=round(time.monotonic() - self._hr_t0, 6),
                request_id=rid,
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
            now_mono = time.monotonic()
            if self._hr_prev_step_ts is not None:
                dt_prev = now_mono - self._hr_prev_step_ts
                self._hr_telemetry.observe_step(
                    dt_s=dt_prev,
                    num_prefill_tokens=self._hr_prev_prefill_toks,
                    num_decode_reqs=self._hr_prev_decode_reqs,
                    num_preemptions=self._hr_pending_preemptions,
                )
                self._hr_pending_preemptions = 0

            self._hr_step += 1
            now_wall = time.time()
            usage, free_blocks, total_blocks = self._hr_kv_state()
            parked: list[Any] = []
            defer_flag = False

            pre_cached_map: dict[str, int] = {}

            if self._hr_cfg.policy != "fcfs_instrumented":
                # 1. Drain and sort waiting queue via public queue methods (TalliedRequestQueue-safe).
                if len(self.waiting) > 0:
                    items: list[Any] = []
                    while len(self.waiting) > 0:
                        items.append(self.waiting.pop_request())
                    scored = []
                    for r in items:
                        info = self._hr_req_info(r)
                        if (
                            self._hr_prefix_caching_enabled
                            and info["request_id"]
                            and info["num_computed_tokens"] == 0
                        ):
                            pre_cached_map[info["request_id"]] = info["cached_tokens"]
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
                            telemetry=self._hr_telemetry,
                        )
                        scored.append((key, info, r))
                    scored.sort(key=lambda triple: triple[0])

                    # 2. Per-request KV-headroom admission: let small requests enter while
                    # parking large prompts that would exceed headroom reserve.
                    rem_free = free_blocks
                    running_cnt = len(self.running)
                    guarded = self._hr_cfg.policy in GUARDED and self._hr_cfg.policy != "guarded_v4_page"
                    if guarded:
                        forecast = self._hr_telemetry.forecast
                        future = sum(forecast.growth(
                            infer_class_and_slo(str(r.request_id))[0], r.num_output_tokens,
                            r.num_prompt_tokens, math.ceil(r.num_computed_tokens/self._hr_block_size),
                            self._hr_block_size) for r in self.running)
                        reserve = dynamic_reserve_blocks(total_blocks,usage,self._hr_cfg,self._hr_telemetry)
                        rem_free = max(0, rem_free-max(0,future-reserve))
                    for _, info, r in scored:
                        uncached = max(
                            1,
                            info["prompt_tokens"]
                            - max(info["cached_tokens"], info["num_computed_tokens"]),
                        )
                        prompt_blocks = math.ceil(uncached / max(1, self._hr_block_size))
                        if guarded:
                            prompt_blocks = forecast.growth(
                                infer_class_and_slo(info["request_id"])[0],
                                info["num_output_tokens"], uncached, 0, self._hr_block_size,
                            )
                        if can_admit_request(
                            prompt_blocks=prompt_blocks,
                            free_blocks=rem_free,
                            total_blocks=total_blocks,
                            num_running=running_cnt,
                            kv_usage=usage,
                            cfg=self._hr_cfg,
                            telemetry=self._hr_telemetry,
                        ):
                            self.waiting.add_request(r)
                            rem_free = max(0, rem_free - prompt_blocks)
                            running_cnt += 1
                        else:
                            parked.append(r)
                            defer_flag = True

                # 3. Record running output progress and order running queue: most-protected at index 0,
                # best preemption victim at tail (-1).
                for r in self.running:
                    rid_r = str(getattr(r, "request_id", ""))
                    n_out_r = int(
                        getattr(r, "num_output_tokens", 0)
                        or len(getattr(r, "output_token_ids", ()) or ())
                    )
                    if rid_r and n_out_r > 0 and not rid_r.startswith("warmup-"):
                        self._hr_req_out_tokens[rid_r] = max(
                            self._hr_req_out_tokens.get(rid_r, 0), n_out_r
                        )
                if len(self.running) > 1:
                    self.running.sort(
                        key=lambda r: victim_eviction_score(
                            self._hr_req_info(r),
                            now_wall,
                            self._hr_cfg,
                            telemetry=self._hr_telemetry,
                        )
                    )

            sched_overhead_s = time.perf_counter() - t_sched

            # Capture pre-admission prefix cache hits for waiting requests not already inspected above.
            if self._hr_prefix_caching_enabled:
                for r in list(self.waiting):
                    rid_w = str(getattr(r, "request_id", ""))
                    if (
                        rid_w
                        and rid_w not in pre_cached_map
                        and int(getattr(r, "num_computed_tokens", 0) or 0) == 0
                    ):
                        pre_cached_map[rid_w] = self._hr_cached_tokens(r)

            ready = prepare_running(self.running, self._hr_cfg.policy)
            if hasattr(self._hr_guard, "pending"):
                ready = [r.request_id for r in self.running
                         if r.num_computed_tokens >= r.num_prompt_tokens
                         and not self._needs_no_more_steps(r)
                         and self.current_step + 1 >= r.next_decode_eligible_step]
            ceiling = self.max_num_scheduled_tokens
            limit = ceiling
            try:
                if self._hr_cfg.policy in GUARDED:
                    prompts = prompt_deadlines(self.running, self.waiting, pre_cached_map, now_wall)
                    limit = self._hr_guard.limit(ready, now_mono, ceiling, usage, prompts)
                    self.max_num_scheduled_tokens = limit
                elif self._hr_cfg.policy in PACED:
                    limit = paced_limit(self.running, self._hr_telemetry, ceiling)
                    self.max_num_scheduled_tokens = limit
                output = super().schedule(throttle_prefills=throttle_prefills)
            finally:
                self.max_num_scheduled_tokens = ceiling
                # Restore parked requests to the back of waiting (keeping newly preempted reqs ahead).
                if parked:
                    for r in parked:
                        self.waiting.add_request(r)

            # Update online completion estimators for finished requests.
            fin_ids = getattr(output, "finished_req_ids", None) or ()
            for fid in fin_ids:
                fid_s = str(fid)
                if fid_s in self._hr_req_out_tokens:
                    self._hr_telemetry.observe_completion(fid_s, self._hr_req_out_tokens.pop(fid_s))
                self._hr_admit_cached_tokens.pop(fid_s, None)
                self._hr_seen_admits.discard(fid_s)

            # Log newly admitted requests using true pre-allocation prefix cache hits.
            new_reqs = getattr(output, "scheduled_new_reqs", None) or ()
            for nr in new_reqs:
                rid = str(getattr(nr, "req_id", getattr(nr, "request_id", "")))
                if rid and rid not in self._hr_seen_admits:
                    self._hr_seen_admits.add(rid)
                    if self._hr_prefix_caching_enabled:
                        nr_comp = getattr(nr, "num_computed_tokens", None)
                        if nr_comp is not None:
                            cached_t = max(0, int(nr_comp))
                        else:
                            cached_t = pre_cached_map.get(rid, 0)
                        req_obj = self.requests.get(rid) if hasattr(self, "requests") else None
                        if req_obj is not None:
                            n_prompt = int(
                                getattr(req_obj, "num_prompt_tokens", 0)
                                or len(getattr(req_obj, "prompt_token_ids", ()) or ())
                            )
                            if n_prompt > 0:
                                cached_t = min(cached_t, n_prompt)
                    else:
                        cached_t = 0
                    self._hr_admit_cached_tokens[rid] = cached_t
                    self._hr_trace.log(
                        "admit",
                        time_s=round(time.monotonic() - self._hr_t0, 6),
                        request_id=rid,
                        policy=self._hr_cfg.policy,
                        cached_tokens=cached_t,
                    )

            # Snapshot step token counts to measure next step's wall duration accurately.
            num_sched_map = getattr(output, "num_scheduled_tokens", None) or {}
            if self._hr_cfg.policy in GUARDED:
                self._hr_guard.record(num_sched_map)
            prefill_toks_step = 0
            decode_reqs_step = 0
            for _rid, n_tok in num_sched_map.items():
                nt = int(n_tok)
                if nt > 1:
                    prefill_toks_step += nt
                elif nt == 1:
                    decode_reqs_step += 1
            if prefill_toks_step > 0 or decode_reqs_step > 0:
                self._hr_prev_step_ts = time.monotonic()
                self._hr_prev_prefill_toks = prefill_toks_step
                self._hr_prev_decode_reqs = decode_reqs_step
            else:
                self._hr_prev_step_ts = None
                self._hr_prev_prefill_toks = 0
                self._hr_prev_decode_reqs = 0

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
                    kv_before=round(usage, 4),
                    kv_usage=round(usage_after, 4),
                    deferred_admission=defer_flag,
                    ready_decodes=ready,
                    in_flight=len(getattr(self._hr_guard, "pending", ())),
                    backlog_ms=round(getattr(self._hr_guard, "buffer_ms", 0), 3),
                    allocations=dict(num_sched_map),
                    token_limit=limit,
                    **({"mode": self._hr_guard.mode, "margin_ms": self._hr_guard.margin_ms,
                        "extra_tokens": self._hr_guard.extra_tokens}
                       if self._hr_cfg.policy in GUARDED else {}),
                    scheduled_tokens=sum(num_sched_map.values()),
                    ewma_decode_tok_s=round(self._hr_telemetry.ewma_decode_tok_s, 2),
                    ewma_prefill_tok_s=round(self._hr_telemetry.ewma_prefill_tok_s, 1),
                    reserve_blocks=dynamic_reserve_blocks(
                        total_blocks, usage, self._hr_cfg, self._hr_telemetry
                    ),
                    preempt_pressure=round(self._hr_telemetry.preempt_pressure, 3),
                    overhead_s=round(sched_overhead_s, 6),
                )

            return output

        def shutdown(self) -> None:
            self._hr_trace.close()
            if hasattr(super(), "shutdown"):
                super().shutdown()
