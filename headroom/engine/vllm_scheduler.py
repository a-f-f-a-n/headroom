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
     ``self.waiting`` entries via ``partition_waiting``. Calibrated v4 stops
     backfilling when an aged, feasible request needs the cache to drain.
- Overrides ``_preempt_request`` solely to emit structured preemption events
  (freed blocks, recomputed tokens, output progress, KV usage) to JSONL.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from headroom.engine.admission import can_admit_request as can_admit_request
from headroom.engine.admission import dynamic_reserve_blocks, partition_waiting
from headroom.engine.admission import should_defer_admission as should_defer_admission
from headroom.engine.eviction import select_victim_index as select_victim_index
from headroom.engine.eviction import victim_eviction_score
from headroom.engine.ordering import score_waiting_request
from headroom.engine.pacing import CalibratedGuard as CalibratedGuard
from headroom.engine.pacing import PaceGuard as PaceGuard
from headroom.engine.pacing import SlackGuard as SlackGuard
from headroom.engine.pacing import guard_for, paced_limit, prepare_running, prompt_deadlines
from headroom.engine.policy_config import CALIBRATED as CALIBRATED
from headroom.engine.policy_config import (
    GUARDED,
    PACED,
    HeadroomVLLMConfig,
)
from headroom.engine.policy_config import SUPPORTED_VLLM_POLICIES as SUPPORTED_VLLM_POLICIES
from headroom.engine.policy_config import V2_POLICIES as V2_POLICIES
from headroom.engine.service import ServiceTargets
from headroom.engine.telemetry import OnlineEngineTelemetry
from headroom.engine.telemetry import infer_class_and_slo as infer_class_and_slo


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
            self._hr_guard = self._make_guard(self._hr_cfg.policy)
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
                admission_mode=self._hr_cfg.admission_mode,
                phase_variant=getattr(self._hr_guard, "variant", None),
                calibrated_profile=bool(getattr(self._hr_guard, "profile", None)),
                time_s=0.0,
                policy=self._hr_cfg.policy,
                total_blocks=self._hr_total_blocks,
                block_size=self._hr_block_size,
                enable_prefix_caching=self._hr_prefix_caching_enabled,
            )

        _make_guard = staticmethod(guard_for)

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
            if self._hr_telemetry.service(rid).workload_class != "reasoning":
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
            targets = ServiceTargets.from_request(request)
            result = super().add_request(request, *args, **kwargs)
            rid = str(request.request_id)
            self._hr_telemetry.targets[rid] = targets
            self._hr_trace.log("enqueue", request_id=rid, **targets.extra_args()["headroom"])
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

        def _hr_score_waiting(self, usage, now_wall, pre_cached_map):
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

            return scored

        def _hr_admissions(self, scored, free_blocks, total_blocks, usage, now_wall):
            candidates = []
            rem_free = free_blocks
            guarded = self._hr_cfg.policy in GUARDED and self._hr_cfg.policy != "guarded_v4_page"
            if guarded:
                forecast = self._hr_telemetry.forecast
                future = sum(
                    forecast.growth(
                        self._hr_telemetry.service(r.request_id).workload_class,
                        r.num_output_tokens,
                        r.num_prompt_tokens,
                        math.ceil(r.num_computed_tokens / self._hr_block_size),
                        self._hr_block_size,
                    )
                    for r in self.running
                )
                reserve = dynamic_reserve_blocks(
                    total_blocks, usage, self._hr_cfg, self._hr_telemetry
                )
                rem_free = max(0, rem_free - max(0, future - reserve))
            for _, info, r in scored:
                uncached = max(
                    1,
                    info["prompt_tokens"] - max(info["cached_tokens"], info["num_computed_tokens"]),
                )
                prompt_blocks = math.ceil(uncached / max(1, self._hr_block_size))
                if guarded:
                    prompt_blocks = forecast.growth(
                        self._hr_telemetry.service(info["request_id"]).workload_class,
                        info["num_output_tokens"],
                        uncached,
                        0,
                        self._hr_block_size,
                    )
                candidates.append((r, prompt_blocks))
            return partition_waiting(
                candidates,
                rem_free,
                total_blocks,
                len(self.running),
                usage,
                self._hr_cfg,
                self._hr_telemetry,
                now_wall,
                self._hr_block_size,
            )

        def _hr_order_running(self, now_wall):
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

        def _hr_step_limit(self, pre_cached_map, now_wall, now_mono, usage):
            ready = prepare_running(self.running, self._hr_cfg.policy)
            if hasattr(self._hr_guard, "pending"):
                ready = [
                    r.request_id
                    for r in self.running
                    if r.num_computed_tokens >= r.num_prompt_tokens
                    and not self._needs_no_more_steps(r)
                    and self.current_step + 1 >= r.next_decode_eligible_step
                ]
            ceiling = self.max_num_scheduled_tokens
            limit = ceiling
            if self._hr_cfg.policy in GUARDED:
                prompts = prompt_deadlines(
                    self.running, self.waiting, pre_cached_map, now_wall, self._hr_telemetry
                )
                limit = self._hr_guard.limit(
                    ready,
                    now_mono,
                    ceiling,
                    usage,
                    prompts,
                    self._hr_telemetry.decode_targets_ms(ready),
                )
            elif self._hr_cfg.policy in PACED:
                limit = paced_limit(self.running, self._hr_telemetry, ceiling)
            return ready, limit

        def _hr_record_step(
            self, output, pre_cached_map, ready, usage, limit, defer_flag, sched_overhead_s
        ):
            # Update online completion estimators for finished requests.
            fin_ids = getattr(output, "finished_req_ids", None) or ()
            for fid in fin_ids:
                fid_s = str(fid)
                if fid_s in self._hr_req_out_tokens:
                    self._hr_telemetry.observe_completion(fid_s, self._hr_req_out_tokens.pop(fid_s))
                self._hr_telemetry.targets.pop(fid_s, None)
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
                    blocked_for_age=self._hr_telemetry.blocked_for_age,
                    ready_decodes=ready,
                    in_flight=len(getattr(self._hr_guard, "pending", ())),
                    backlog_ms=round(getattr(self._hr_guard, "buffer_ms", 0), 3),
                    allocations=dict(num_sched_map),
                    token_limit=limit,
                    **(
                        {
                            "mode": self._hr_guard.mode,
                            "margin_ms": self._hr_guard.margin_ms,
                            "extra_tokens": self._hr_guard.extra_tokens,
                        }
                        if self._hr_cfg.policy in GUARDED
                        else {}
                    ),
                    scheduled_tokens=sum(num_sched_map.values()),
                    ewma_decode_tok_s=round(self._hr_telemetry.ewma_decode_tok_s, 2),
                    ewma_prefill_tok_s=round(self._hr_telemetry.ewma_prefill_tok_s, 1),
                    reserve_blocks=dynamic_reserve_blocks(
                        total_after, usage, self._hr_cfg, self._hr_telemetry
                    ),
                    preempt_pressure=round(self._hr_telemetry.preempt_pressure, 3),
                    overhead_s=round(sched_overhead_s, 6),
                )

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
            self._hr_telemetry.blocked_for_age = False
            parked = []
            pre_cached_map = {}
            if self._hr_cfg.policy != "fcfs_instrumented":
                if len(self.waiting):
                    scored = self._hr_score_waiting(usage, now_wall, pre_cached_map)
                    admitted, parked = self._hr_admissions(
                        scored, free_blocks, total_blocks, usage, now_wall
                    )
                    for request in admitted:
                        self.waiting.add_request(request)
                self._hr_order_running(now_wall)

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

            ceiling = self.max_num_scheduled_tokens
            try:
                ready, limit = self._hr_step_limit(pre_cached_map, now_wall, now_mono, usage)
                self.max_num_scheduled_tokens = limit
                output = super().schedule(throttle_prefills=throttle_prefills)
            finally:
                self.max_num_scheduled_tokens = ceiling
                # Restore parked requests to the back of waiting (keeping newly preempted reqs ahead).
                if parked:
                    for r in parked:
                        self.waiting.add_request(r)

            self._hr_record_step(
                output, pre_cached_map, ready, usage, limit, bool(parked), sched_overhead_s
            )
            return output

        def shutdown(self) -> None:
            self._hr_trace.close()
            if hasattr(super(), "shutdown"):
                super().shutdown()
