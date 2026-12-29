"""Discrete-event iteration-level LLM inference simulator."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field

from headroom.profiling.trace import TraceWriter
from headroom.schedulers.base import SchedulerPolicy, blocks_for_tokens
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.native import NativePlanner
from headroom.types import (
    EngineState,
    RequestPhase,
    RequestRecord,
    RequestSpec,
    RequestView,
)


@dataclass
class _SimRequest:
    """Internal mutable request state held by the simulator (never exposed directly)."""

    spec: RequestSpec
    phase: RequestPhase = RequestPhase.WAITING
    replay_tokens: int = 0
    prefilled_tokens: int = 0
    cached_prefix_tokens: int = 0
    generated_tokens: int = 0
    first_scheduled_time_s: float | None = None
    first_token_time_s: float | None = None
    first_answer_token_time_s: float | None = None
    last_token_time_s: float | None = None
    completion_time_s: float | None = None
    token_timestamps_s: list[float] = field(default_factory=list)
    num_preemptions: int = 0
    recomputed_tokens: int = 0
    service_time_s: float = 0.0
    quantum_used_tokens: int = 0
    last_run_time_s: float = 0.0
    error: str | None = None

    @property
    def kv_tokens(self) -> int:
        return self.prefilled_tokens + self.generated_tokens - self.replay_tokens

    def kv_blocks(self, block_size: int) -> int:
        return blocks_for_tokens(self.kv_tokens, block_size)

    @property
    def in_reasoning_phase(self) -> bool:
        return (
            self.spec.reasoning_tokens > 0
            and self.phase == RequestPhase.REASONING
            and self.generated_tokens < self.spec.reasoning_tokens
        )

    def to_view(self, block_size: int, oracle: bool) -> RequestView:
        return RequestView(
            request_id=self.spec.request_id,
            arrival_time_s=self.spec.arrival_time_s,
            prompt_tokens=self.spec.prompt_tokens,
            cached_prefix_tokens=self.cached_prefix_tokens,
            replay_tokens=self.replay_tokens,
            prefilled_tokens=self.prefilled_tokens,
            generated_tokens=self.generated_tokens,
            phase=self.phase,
            workload_class=self.spec.workload_class,
            priority=self.spec.priority,
            ttft_slo_s=self.spec.ttft_slo_s,
            ttfat_slo_s=self.spec.ttfat_slo_s,
            tpot_slo_s=self.spec.tpot_slo_s,
            e2e_slo_s=self.spec.e2e_slo_s,
            first_scheduled_time_s=self.first_scheduled_time_s,
            first_token_time_s=self.first_token_time_s,
            first_answer_token_time_s=self.first_answer_token_time_s,
            last_token_time_s=self.last_token_time_s,
            kv_blocks=self.kv_blocks(block_size),
            num_preemptions=self.num_preemptions,
            recomputed_tokens=self.recomputed_tokens,
            service_time_s=self.service_time_s,
            in_reasoning_phase=self.in_reasoning_phase,
            quantum_used_tokens=self.quantum_used_tokens,
            last_run_time_s=self.last_run_time_s,
            oracle_target_output_tokens=self.spec.target_output_tokens if oracle else None,
            oracle_reasoning_tokens=self.spec.reasoning_tokens if oracle else None,
            metadata=dict(self.spec.metadata),
        )

    def to_record(self, policy_name: str) -> RequestRecord:
        return RequestRecord(
            request_id=self.spec.request_id,
            workload_class=self.spec.workload_class.value,
            arrival_time_s=self.spec.arrival_time_s,
            prompt_tokens=self.spec.prompt_tokens,
            cached_prefix_tokens=self.cached_prefix_tokens,
            output_tokens=self.generated_tokens,
            reasoning_tokens=min(self.generated_tokens, self.spec.reasoning_tokens),
            first_scheduled_time_s=self.first_scheduled_time_s,
            first_token_time_s=self.first_token_time_s,
            first_answer_token_time_s=self.first_answer_token_time_s,
            completion_time_s=self.completion_time_s,
            token_timestamps_s=list(self.token_timestamps_s),
            num_preemptions=self.num_preemptions,
            recomputed_tokens=self.recomputed_tokens,
            ttft_slo_s=self.spec.ttft_slo_s,
            ttfat_slo_s=self.spec.ttfat_slo_s,
            tpot_slo_s=self.spec.tpot_slo_s,
            e2e_slo_s=self.spec.e2e_slo_s,
            status="completed" if self.phase == RequestPhase.COMPLETED else "failed",
            error=self.error,
            is_simulated=True,
            policy_name=policy_name,
            metadata=dict(self.spec.metadata),
        )


@dataclass
class SimulationResult:
    """Outputs and diagnostics from a completed discrete-event simulation run."""

    policy_name: str
    oracle: bool
    config: SimulatorConfig
    records: list[RequestRecord]
    total_time_s: float
    num_iterations: int
    total_scheduler_overhead_s: float
    peak_kv_occupancy: float
    mean_kv_occupancy: float
    skipped_decodes: int = 0
    kv_occupancy_timeline: list[tuple[float, float]] = field(default_factory=list)
    queue_depth_timeline: list[tuple[float, int]] = field(default_factory=list)
    preemption_events: list[tuple[float, str, int]] = field(default_factory=list)
    is_simulated: bool = True


class PrefixLRU(OrderedDict):
    """Disposable prefix blocks. Peeking in the queue never changes recency."""

    def __init__(self, cfg):
        super().__init__()
        self.block = cfg.block_size_tokens
        self.capacity = (
            cfg.total_kv_blocks if cfg.prefix_cache_blocks is None else cfg.prefix_cache_blocks
        )
        self.unbounded = cfg.legacy_unbounded_prefix
        self.used = 0
        if self.capacity < 0:
            raise ValueError("Negative prefix cache capacity")

    def store(self, key, tokens):
        if not self.unbounded and blocks_for_tokens(tokens, self.block) > self.capacity:
            return
        old = self.pop(key, 0)
        self[key] = max(old, tokens)
        self.used += blocks_for_tokens(self[key], self.block) - blocks_for_tokens(old, self.block)
        while not self.unbounded and self.used > self.capacity:
            _, n = self.popitem(last=False)
            self.used -= blocks_for_tokens(n, self.block)


class DiscreteEventSimulator:
    """CPU-based discrete-event simulator for iteration-level LLM scheduling."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.config = config or SimulatorConfig()

    def _used_blocks(self, running: list[_SimRequest]) -> int:
        bs = self.config.block_size_tokens
        return sum(r.kv_blocks(bs) for r in running)

    def _maybe_refresh_prefix_hit(self, req: _SimRequest, cached_prefix_groups: PrefixLRU) -> None:
        if (
            self.config.enable_prefix_caching
            and req.spec.prefix_group_id
            and req.spec.prefix_group_id in cached_prefix_groups
            and req.spec.shared_prefix_tokens > 0
        ):
            req.cached_prefix_tokens = min(
                req.spec.shared_prefix_tokens,
                cached_prefix_groups[req.spec.prefix_group_id],
                max(0, req.spec.prompt_tokens - 1),
            )
        else:
            req.cached_prefix_tokens = 0

    def run(
        self,
        requests: list[RequestSpec],
        policy: SchedulerPolicy,
        trace: TraceWriter | None = None,
        max_iterations: int = 250_000,
    ) -> SimulationResult:
        """Simulate executing ``requests`` under ``policy`` until completion."""
        cfg = self.config
        pending = sorted(requests, key=lambda r: (r.arrival_time_s, r.request_id))
        pending_idx = 0
        waiting: list[_SimRequest] = []
        running: list[_SimRequest] = []
        preempted: list[_SimRequest] = []
        finished: list[_SimRequest] = []
        cached_prefix_groups = PrefixLRU(cfg)
        if cfg.batch_construction not in ("legacy", "vllm_exact") or cfg.native_overhead_s < 0:
            raise ValueError("Invalid batch construction or step overhead")
        native = NativePlanner(policy) if cfg.batch_construction == "vllm_exact" else None

        now_s = pending[0].arrival_time_s if pending else 0.0
        num_iterations = 0
        scheduler_overhead_s = 0.0
        peak_occ = 0.0
        occ_sum = 0.0
        kv_timeline: list[tuple[float, float]] = []
        q_timeline: list[tuple[float, int]] = []
        preemption_events: list[tuple[float, str, int]] = []

        def admit_arrivals() -> None:
            nonlocal pending_idx
            while pending_idx < len(pending) and pending[pending_idx].arrival_time_s <= now_s:
                spec = pending[pending_idx]
                sr = _SimRequest(spec=spec, last_run_time_s=spec.arrival_time_s)
                self._maybe_refresh_prefix_hit(sr, cached_prefix_groups)
                waiting.append(sr)
                if trace:
                    trace.log(
                        "arrival",
                        now_s,
                        request_id=spec.request_id,
                        prompt_tokens=spec.prompt_tokens,
                        workload_class=spec.workload_class.value,
                    )
                pending_idx += 1

        while pending_idx < len(pending) or waiting or running or preempted:
            if num_iterations >= max_iterations:
                raise RuntimeError(f"Simulator hit max_iterations={max_iterations}")

            # Fast-forward when idle.
            if not waiting and not running and not preempted and pending_idx < len(pending):
                now_s = max(now_s, pending[pending_idx].arrival_time_s)

            admit_arrivals()

            if cfg.reject_unrecoverable:
                # Best-case cost under this simulator: no interference, no queueing,
                # and full potential prefix reuse. Never reject running requests.
                if type(cfg) is not SimulatorConfig:
                    raise ValueError("Rejection requires the analytic step model")
                for r in list(waiting):
                    tokens = max(
                        0,
                        r.spec.prompt_tokens
                        - (r.spec.shared_prefix_tokens if cfg.enable_prefix_caching else 0),
                    )
                    minimum = cfg.estimate_step_time_s(tokens, 0, 0)
                    if now_s - r.spec.arrival_time_s + minimum > r.spec.e2e_slo_s:
                        waiting.remove(r)
                        r.phase = RequestPhase.FAILED
                        r.completion_time_s = now_s
                        r.error = "rejected_unrecoverable"
                        finished.append(r)
                if not waiting and not running and not preempted:
                    continue

            # Refresh prefix-hit visibility for waiting/preempted requests.
            for r in waiting:
                self._maybe_refresh_prefix_hit(r, cached_prefix_groups)
            for r in preempted:
                self._maybe_refresh_prefix_hit(r, cached_prefix_groups)

            used_blocks = self._used_blocks(running)
            occ = used_blocks / max(1, cfg.total_kv_blocks)
            peak_occ = max(peak_occ, occ)
            occ_sum += occ
            if num_iterations % 10 == 0:
                kv_timeline.append((now_s, occ))
                q_timeline.append((now_s, len(waiting) + len(preempted)))

            state = EngineState(
                now_s=now_s,
                total_kv_blocks=cfg.total_kv_blocks,
                used_kv_blocks=used_blocks,
                block_size_tokens=cfg.block_size_tokens,
                max_num_seqs=cfg.max_num_seqs,
                max_num_batched_tokens=cfg.max_num_batched_tokens,
                enable_prefix_caching=cfg.enable_prefix_caching,
                waiting=[r.to_view(cfg.block_size_tokens, policy.oracle) for r in waiting],
                running=[r.to_view(cfg.block_size_tokens, policy.oracle) for r in running],
                preempted=[r.to_view(cfg.block_size_tokens, policy.oracle) for r in preempted],
                cached_prefix_groups=set(cached_prefix_groups),
            )

            t0 = time.perf_counter()
            plan = native.build(state) if native else policy.build_batch(state)
            if native:
                order = {rid: i for i, rid in enumerate(native.order)}
                running.sort(key=lambda r: order[r.spec.request_id])
            scheduler_overhead_s += time.perf_counter() - t0

            # Lookup map for admitting requests
            pool_map: dict[str, _SimRequest] = {r.spec.request_id: r for r in waiting + preempted}
            newly_admitted_ids: list[str] = []
            for rid in plan.admit_ids:
                sr = pool_map.get(rid)
                if sr is None or sr in running:
                    continue
                if sr in waiting:
                    waiting.remove(sr)
                if sr in preempted:
                    preempted.remove(sr)
                if sr.prefilled_tokens == 0 and sr.cached_prefix_tokens > 0:
                    sr.prefilled_tokens = sr.cached_prefix_tokens
                sr.phase = RequestPhase.PREFILL
                running.append(sr)
                newly_admitted_ids.append(rid)

            # Enforce KV memory invariants before executing step.
            run_map = {r.spec.request_id: r for r in running}
            preempt_penalty_s = 0.0
            step_preemptions = 0

            def projected_blocks(current_plan=plan) -> int:
                total = 0
                for r in running:
                    add_prefill = current_plan.prefill_chunks.get(r.spec.request_id, 0)
                    add_decode = 1 if r.spec.request_id in current_plan.decode_ids else 0
                    # Finishing prefill also produces the first output token.
                    first_tok = (
                        1
                        if (
                            add_prefill > 0
                            and r.generated_tokens == 0
                            and r.prefilled_tokens + add_prefill >= r.spec.prompt_tokens
                        )
                        else 0
                    )
                    total += blocks_for_tokens(
                        r.kv_tokens + add_prefill + add_decode + first_tok,
                        cfg.block_size_tokens,
                    )
                return total

            # First back out newly admitted requests from this iteration before preempting
            # established running work (prevents admit-then-evict livelock).
            while (
                projected_blocks() > cfg.total_kv_blocks and newly_admitted_ids and len(running) > 1
            ):
                cancel_id = newly_admitted_ids.pop()
                sr = run_map.pop(cancel_id, None)
                if sr is None:
                    continue
                running.remove(sr)
                plan.prefill_chunks.pop(cancel_id, None)
                plan.decode_ids = [d for d in plan.decode_ids if d != cancel_id]
                sr.prefilled_tokens = 0
                sr.phase = (
                    RequestPhase.PREEMPTED if sr.num_preemptions > 0 else RequestPhase.WAITING
                )
                if sr.num_preemptions > 0:
                    preempted.append(sr)
                else:
                    waiting.append(sr)

            def _fail_request(
                sr: _SimRequest,
                error: str,
                current_plan=plan,
                current_run_map=run_map,
                cur_now_s: float = now_s,
            ) -> None:
                if sr in running:
                    running.remove(sr)
                current_run_map.pop(sr.spec.request_id, None)
                current_plan.prefill_chunks.pop(sr.spec.request_id, None)
                current_plan.decode_ids = [
                    d for d in current_plan.decode_ids if d != sr.spec.request_id
                ]
                sr.phase = RequestPhase.FAILED
                sr.error = error
                sr.completion_time_s = cur_now_s
                finished.append(sr)
                if trace:
                    trace.log("oom_fail", cur_now_s, request_id=sr.spec.request_id, error=error)

            def _preempt_victim(
                victim: _SimRequest,
                current_plan=plan,
                current_run_map=run_map,
                cur_now_s: float = now_s,
            ) -> None:
                nonlocal preempt_penalty_s, step_preemptions
                running.remove(victim)
                current_run_map.pop(victim.spec.request_id, None)
                current_plan.prefill_chunks.pop(victim.spec.request_id, None)
                current_plan.decode_ids = [
                    d for d in current_plan.decode_ids if d != victim.spec.request_id
                ]

                freed_blocks = victim.kv_blocks(cfg.block_size_tokens)
                recompute_lost = (
                    max(0, victim.prefilled_tokens - victim.cached_prefix_tokens)
                    + victim.generated_tokens
                    - victim.replay_tokens
                )
                victim.recomputed_tokens += recompute_lost
                victim.prefilled_tokens = 0
                victim.replay_tokens = victim.generated_tokens
                victim.quantum_used_tokens = 0
                victim.num_preemptions += 1
                step_preemptions += 1
                if victim.num_preemptions > 50:
                    victim.phase = RequestPhase.FAILED
                    victim.error = "preemption_thrash_limit"
                    victim.completion_time_s = cur_now_s
                    finished.append(victim)
                else:
                    victim.phase = RequestPhase.PREEMPTED
                    preempted.append(victim)
                preempt_penalty_s += cfg.preemption_overhead_s
                preemption_events.append((cur_now_s, victim.spec.request_id, freed_blocks))
                if trace:
                    trace.log(
                        "preempt",
                        cur_now_s,
                        request_id=victim.spec.request_id,
                        policy=policy.name,
                        reason="projected KV capacity exceeded",
                        freed_blocks=freed_blocks,
                        recompute_lost=recompute_lost,
                    )

            def _pick_and_preempt_victim(
                current_run_map=run_map,
                cur_now_s: float = now_s,
            ) -> bool:
                victim_views = [r.to_view(cfg.block_size_tokens, policy.oracle) for r in running]
                v_state = EngineState(
                    now_s=cur_now_s,
                    total_kv_blocks=cfg.total_kv_blocks,
                    used_kv_blocks=projected_blocks(),
                    block_size_tokens=cfg.block_size_tokens,
                    max_num_seqs=cfg.max_num_seqs,
                    max_num_batched_tokens=cfg.max_num_batched_tokens,
                    enable_prefix_caching=cfg.enable_prefix_caching,
                    waiting=[],
                    running=victim_views,
                    preempted=[],
                    cached_prefix_groups=set(cached_prefix_groups),
                )
                victim_view = policy.select_preemption_victim(victim_views, v_state)
                if victim_view is None:
                    return False
                _preempt_victim(current_run_map[victim_view.request_id])
                return True

            while projected_blocks() > cfg.total_kv_blocks:
                if len(running) == 1:
                    # Cannot fit even a single request (including first output token): fail cleanly.
                    _fail_request(running[0], "kv_capacity_exceeded")
                    break

                if not _pick_and_preempt_victim():
                    break

            if trace:
                for rid in newly_admitted_ids:
                    if rid in run_map:
                        trace.log("admit", now_s, request_id=rid, policy=policy.name)
            # Calculate iteration compute time.
            num_prefill_tokens = sum(plan.prefill_chunks.values())
            num_decode_tokens = len(plan.decode_ids)
            total_batch_kv = sum(
                r.kv_tokens
                for r in running
                if r.spec.request_id in plan.prefill_chunks or r.spec.request_id in plan.decode_ids
            )
            dt = preempt_penalty_s + cfg.estimate_step_time_s(
                num_prefill_tokens=num_prefill_tokens,
                num_decode_tokens=num_decode_tokens,
                total_kv_tokens_in_batch=total_batch_kv,
            )

            # Guard against zero-progress plan (e.g., aggressive reserve) by stepping cleanly.
            if num_prefill_tokens == 0 and num_decode_tokens == 0:
                if running:
                    first = running[0]
                    is_prefill = first.prefilled_tokens < (
                        first.spec.prompt_tokens + first.replay_tokens
                    )
                    if is_prefill:
                        chunk = min(
                            (first.spec.prompt_tokens + first.replay_tokens)
                            - first.prefilled_tokens,
                            cfg.max_num_batched_tokens,
                        )
                        first_tok = (
                            1
                            if first.generated_tokens == 0
                            and first.prefilled_tokens + chunk
                            >= (first.spec.prompt_tokens + first.replay_tokens)
                            else 0
                        )
                        needed = blocks_for_tokens(
                            first.kv_tokens + chunk + first_tok, cfg.block_size_tokens
                        )
                    else:
                        chunk = 0
                        needed = blocks_for_tokens(first.kv_tokens + 1, cfg.block_size_tokens)
                    other_blocks = sum(r.kv_blocks(cfg.block_size_tokens) for r in running[1:])
                    if needed + other_blocks > cfg.total_kv_blocks:
                        if len(running) > 1:
                            if not _pick_and_preempt_victim():
                                _preempt_victim(running[-1])
                        else:
                            _fail_request(first, "kv_capacity_exceeded")
                        continue
                    if is_prefill:
                        plan.prefill_chunks[first.spec.request_id] = chunk
                        num_prefill_tokens = chunk
                    else:
                        plan.decode_ids.append(first.spec.request_id)
                        num_decode_tokens = 1
                    dt = preempt_penalty_s + cfg.estimate_step_time_s(
                        num_prefill_tokens, num_decode_tokens, first.kv_tokens
                    )
                else:
                    # No running request could be admitted due to KV limits -> fail head of queue cleanly.
                    if waiting or preempted:
                        stuck = (preempted or waiting).pop(0)
                        _fail_request(stuck, "kv_capacity_exceeded")
                    continue

            if native:
                dt += cfg.native_overhead_s
            for key in plan.admit_ids:
                req = run_map.get(key)
                if req and req.cached_prefix_tokens:
                    cached_prefix_groups.move_to_end(req.spec.prefix_group_id)
            now_s += dt
            num_iterations += 1
            for rid in (*plan.prefill_chunks, *plan.decode_ids):
                active = run_map.get(rid)
                if active and active.first_scheduled_time_s is None:
                    active.first_scheduled_time_s = now_s - dt
            completed_before = len(finished)
            if native:
                native.observe(plan, dt, step_preemptions)
            else:
                policy.record_grants(plan)
            policy.on_step_complete(dt, num_prefill_tokens, num_decode_tokens, step_preemptions)

            # Advance prefill chunks.
            for rid, chunk in list(plan.prefill_chunks.items()):
                sr = run_map.get(rid)
                if sr is None:
                    continue
                sr.prefilled_tokens = min(
                    sr.spec.prompt_tokens + sr.replay_tokens, sr.prefilled_tokens + chunk
                )
                sr.service_time_s += dt
                sr.last_run_time_s = now_s
                sr.quantum_used_tokens += chunk
                if sr.prefilled_tokens >= sr.spec.prompt_tokens + sr.replay_tokens:
                    if sr.replay_tokens:
                        sr.prefilled_tokens -= sr.replay_tokens
                        sr.replay_tokens = 0
                        sr.phase = (
                            RequestPhase.REASONING
                            if sr.generated_tokens <= sr.spec.reasoning_tokens
                            else RequestPhase.ANSWERING
                        )
                    if (
                        cfg.enable_prefix_caching
                        and sr.spec.prefix_group_id
                        and sr.spec.shared_prefix_tokens > 0
                    ):
                        cached_prefix_groups.store(
                            sr.spec.prefix_group_id, sr.spec.shared_prefix_tokens
                        )
                    # Prefill produces the first output token.
                    if sr.generated_tokens == 0:
                        sr.generated_tokens = 1
                        sr.first_token_time_s = now_s
                        sr.last_token_time_s = now_s
                        sr.token_timestamps_s.append(now_s)
                        if sr.spec.reasoning_tokens > 0:
                            sr.phase = RequestPhase.REASONING
                        else:
                            sr.first_answer_token_time_s = now_s
                            sr.phase = RequestPhase.ANSWERING
                        if sr.generated_tokens >= sr.spec.target_output_tokens:
                            self._complete_request(sr, now_s, running, finished, policy, cfg, trace)

            # Advance decode iterations.
            for rid in list(plan.decode_ids):
                sr = run_map.get(rid)
                if sr is None or sr.phase in (RequestPhase.COMPLETED, RequestPhase.FAILED):
                    continue
                sr.generated_tokens += 1
                sr.service_time_s += dt
                sr.last_run_time_s = now_s
                sr.last_token_time_s = now_s
                sr.quantum_used_tokens += 1
                sr.token_timestamps_s.append(now_s)
                if sr.spec.reasoning_tokens > 0 and sr.generated_tokens > sr.spec.reasoning_tokens:
                    if sr.first_answer_token_time_s is None:
                        sr.first_answer_token_time_s = now_s
                        if trace:
                            trace.log(
                                "phase_transition", now_s, request_id=rid, to_phase="answering"
                            )
                    sr.phase = RequestPhase.ANSWERING
                if sr.generated_tokens >= sr.spec.target_output_tokens:
                    self._complete_request(sr, now_s, running, finished, policy, cfg, trace)

            if native:
                for done in finished[completed_before:]:
                    native.live.observe_completion(done.spec.request_id, done.generated_tokens)
                    native.live.targets.pop(done.spec.request_id, None)

        total_time = max(0.0, now_s - (pending[0].arrival_time_s if pending else 0.0))
        mean_occ = occ_sum / max(1, num_iterations)
        records = [r.to_record(policy.name) for r in finished]
        records.sort(key=lambda r: (r.arrival_time_s, r.request_id))
        return SimulationResult(
            policy_name=policy.name,
            oracle=policy.oracle,
            config=cfg,
            records=records,
            total_time_s=total_time,
            num_iterations=num_iterations,
            skipped_decodes=native.skips if native else 0,
            total_scheduler_overhead_s=scheduler_overhead_s,
            peak_kv_occupancy=peak_occ,
            mean_kv_occupancy=mean_occ,
            kv_occupancy_timeline=kv_timeline,
            queue_depth_timeline=q_timeline,
            preemption_events=preemption_events,
            is_simulated=True,
        )

    @staticmethod
    def _complete_request(
        sr: _SimRequest,
        now_s: float,
        running: list[_SimRequest],
        finished: list[_SimRequest],
        policy: SchedulerPolicy,
        cfg: SimulatorConfig,
        trace: TraceWriter | None,
    ) -> None:
        sr.phase = RequestPhase.COMPLETED
        sr.completion_time_s = now_s
        if sr in running:
            running.remove(sr)
        finished.append(sr)
        policy.on_request_complete(
            sr.to_view(cfg.block_size_tokens, policy.oracle), sr.generated_tokens
        )
        if trace:
            trace.log(
                "complete",
                now_s,
                request_id=sr.spec.request_id,
                output_tokens=sr.generated_tokens,
                num_preemptions=sr.num_preemptions,
            )
