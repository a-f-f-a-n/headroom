"""Synchronous, single-stage vLLM 0.35.0 running pass for Headroom's text workloads."""

from math import ceil
from types import SimpleNamespace

from headroom.engine import vllm_scheduler as v
from headroom.engine.service import ServiceTargets
from headroom.schedulers.base import BatchPlan


def allocate(running, waiting, limit, slots):
    """Native running pass spends a single budget before the waiting pass."""
    plan = BatchPlan()
    for queue, new in ((running, False), (waiting, True)):
        for r in queue:
            if limit <= 0 or (new and slots <= 0):
                break
            if new:
                slots -= 1
                plan.admit_ids.append(r.request_id)
            left = r.num_prompt_tokens - r.num_computed_tokens
            if left > 0:
                n = min(limit, left)
                plan.prefill_chunks[r.request_id] = n
            else:
                n = 1
                plan.decode_ids.append(r.request_id)
            limit -= n
    return plan


class NativePlanner:
    def __init__(self, policy):
        name = policy.name
        if name == "fcfs":
            name = "fcfs_instrumented"
        if name not in v.SUPPORTED_VLLM_POLICIES:
            raise ValueError(f"No native adapter for {name}")
        self.cfg = v.HeadroomVLLMConfig(policy=name)
        self.live = v.OnlineEngineTelemetry(ewma_prefill_tok_s=self.cfg.est_prefill_tok_s)
        self.guard = getattr(policy, "guard", None)
        self.skips = 0

    def build(self, state):
        cfg = self.cfg
        now = state.now_s
        bs = state.block_size_tokens
        usage = state.kv_occupancy

        def proxy(r):
            if r.request_id not in self.live.targets:
                self.live.targets[r.request_id] = ServiceTargets(
                    r.workload_class, r.ttft_slo_s, r.ttfat_slo_s, r.tpot_slo_s, r.e2e_slo_s
                )
            # The last sampled token has not entered KV yet.
            p = r.prompt_tokens + r.replay_tokens
            computed = r.prefilled_tokens + max(0, r.generated_tokens - r.replay_tokens - 1)
            return SimpleNamespace(
                request_id=r.request_id,
                arrival_time=r.arrival_time_s,
                num_prompt_tokens=p,
                num_output_tokens=r.generated_tokens,
                num_computed_tokens=computed,
                cached_tokens=r.cached_prefix_tokens,
                kv_blocks=max(1, ceil(computed / bs)),
                in_reasoning=r.in_reasoning_phase,
                num_preemptions=r.num_preemptions,
            )

        running = list(map(proxy, state.running))
        waiting = list(map(proxy, (*state.preempted, *state.waiting)))
        if cfg.policy != "fcfs_instrumented":
            running.sort(
                key=lambda r: v.victim_eviction_score(
                    dict(vars(r), prompt_tokens=r.num_prompt_tokens), now, cfg, self.live
                )
            )
            waiting.sort(
                key=lambda r: v.score_waiting_request(
                    r.request_id,
                    r.arrival_time,
                    r.num_prompt_tokens,
                    r.cached_tokens,
                    r.num_output_tokens,
                    r.num_computed_tokens,
                    r.in_reasoning,
                    usage,
                    now,
                    cfg,
                    self.live,
                )
            )
        ready = v.prepare_running(running, cfg.policy)
        free = state.free_kv_blocks
        guarded = cfg.policy in v.GUARDED

        def growth(r, tokens, resident):
            return self.live.forecast.growth(
                self.live.service(r.request_id).workload_class,
                r.num_output_tokens,
                tokens,
                resident,
                bs,
            )

        forecast = guarded and cfg.policy != "guarded_v4_page"
        if forecast:
            future = sum(
                growth(r, r.num_prompt_tokens, ceil(r.num_computed_tokens / bs)) for r in running
            )
            free -= max(
                0, future - v.dynamic_reserve_blocks(state.total_kv_blocks, usage, cfg, self.live)
            )
        admitted = []
        for r in waiting:
            r.num_computed_tokens = min(r.cached_tokens, r.num_prompt_tokens - 1)
            work = r.num_prompt_tokens - r.num_computed_tokens
            blocks = growth(r, work, 0) if forecast else ceil(work / bs)
            if v.can_admit_request(
                blocks,
                free,
                state.total_kv_blocks,
                len(running) + len(admitted),
                usage,
                cfg,
                self.live,
            ):
                admitted.append(r)
                free -= blocks
        limit = state.max_num_batched_tokens
        if guarded:
            prompts = v.prompt_deadlines(running, admitted, {}, now, self.live)
            limit = self.guard.limit(
                ready, now, limit, usage, prompts, self.live.decode_targets_ms(ready)
            )
        elif cfg.policy in v.PACED:
            limit = v.paced_limit(running, self.live, limit)
        self.ready = set(ready)
        self.order = [r.request_id for r in running]
        return allocate(running, admitted, limit, state.max_num_seqs - len(running))

    def observe(self, plan, dt, preemptions):
        grants = dict.fromkeys(plan.decode_ids, 1) | plan.prefill_chunks
        self.skips += len(self.ready - grants.keys())
        if self.guard is not None:
            self.guard.record(grants)
        self.live.observe_step(
            dt,
            sum(n for n in grants.values() if n > 1),
            sum(n == 1 for n in grants.values()),
            preemptions,
        )
