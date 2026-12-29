"""Simulator counterpart of the guarded_v4 synchronous controller."""

from math import ceil

from headroom.engine.admission import protection
from headroom.engine.forecast import GrowthForecast, release_cost
from headroom.engine.pacing import PaceGuard, guard_for
from headroom.engine.policy_config import ADMISSION_MODES
from headroom.schedulers.adaptive import HeadroomAdaptiveV2Policy


class GuardedV4(HeadroomAdaptiveV2Policy):
    name = "guarded_v4"
    guarantees_no_starvation = False

    def __init__(self, *, predict_growth=True, **kwargs):
        super().__init__(**kwargs)
        self.guard = PaceGuard()
        self.forecast = GrowthForecast()
        self.predict_growth = predict_growth
        self.future = 0

    def on_request_complete(self, req, output_tokens):
        self.forecast.observe(req.workload_class, output_tokens)
        super().on_request_complete(req, output_tokens)

    def estimate_output_tokens(self, req):
        return self.forecast.remaining(req.workload_class, req.generated_tokens)

    def required_initial_blocks(self, req, state):
        if not self.predict_growth:
            return super().required_initial_blocks(req, state)
        return self.forecast.growth(
            req.workload_class, req.generated_tokens, req.prompt_tokens, 0, state.block_size_tokens
        )

    def can_admit(self, req, free_blocks, num_running, state):
        if num_running == 0 and self.predict_growth:
            return (
                state.max_num_seqs > 0
                and ceil(req.prompt_tokens / state.block_size_tokens) <= free_blocks
            )
        return super().can_admit(req, free_blocks, num_running, state)

    def admission_block_reserve(self, state):
        return max(self.future, super().admission_block_reserve(state))

    def _score(self, req, state):
        tier, score, arrived, key = super()._score(req, state)
        if tier and req.workload_class == "reasoning" and req.first_answer_token_time_s is None:
            # Admit early enough to leave room for hidden reasoning before the visible answer.
            score -= 2.5
        return tier, score, arrived, key

    def select_preemption_victim(self, running, state):
        return max(
            running,
            key=lambda r: release_cost(
                r.kv_blocks,
                r.prefilled_tokens + r.generated_tokens,
                r.cached_prefix_tokens,
                self.estimate_output_tokens(r),
                r.num_preemptions,
                r.in_reasoning_phase,
            ),
            default=None,
        )

    def build_batch(self, state):
        self.future = (
            sum(
                self.forecast.growth(
                    r.workload_class,
                    r.generated_tokens,
                    r.prompt_tokens,
                    r.kv_blocks,
                    state.block_size_tokens,
                )
                for r in state.running
            )
            if self.predict_growth
            else 0
        )
        plan = super().build_batch(state)
        ids = plan.decode_ids
        requests = {r.request_id: r for r in (*state.running, *state.waiting, *state.preempted)}
        prompts = (
            (
                max(
                    1,
                    requests[k].remaining_prompt_tokens
                    - (requests[k].cached_prefix_tokens if not requests[k].prefilled_tokens else 0),
                ),
                1000 * (requests[k].arrival_time_s + requests[k].ttft_slo_s - state.now_s),
            )
            for k in plan.prefill_chunks
            if not requests[k].generated_tokens
        )
        targets = {k: 1000 * requests[k].tpot_slo_s for k in ids}
        budget = self.guard.limit(
            ids, state.now_s, state.max_num_batched_tokens, state.kv_occupancy, prompts, targets
        ) - len(ids)
        for key, size in list(plan.prefill_chunks.items()):
            if budget <= 0:
                del plan.prefill_chunks[key]
            else:
                plan.prefill_chunks[key] = min(size, budget)
                budget -= plan.prefill_chunks[key]
        plan.admit_ids = [k for k in plan.admit_ids if k in plan.prefill_chunks]
        return plan

    def record_grants(self, plan):
        self.guard.record(dict.fromkeys(plan.decode_ids, 1) | plan.prefill_chunks)


class SlackGuardedV4(GuardedV4):
    """Frozen opt-in v4 configuration from the CPU frontier."""

    name = "guarded_v4_slack"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.guard = guard_for(self.name)


class TableGuardedV4(GuardedV4):
    name = "guarded_v4_table"

    def order_waiting(self, candidates, state):
        self.reserved = 0
        ordered = super().order_waiting(candidates, state)
        if self.name != "guarded_v4_table" or not self.enable_aging:
            return ordered
        due, weight = protection(
            (
                (r, r.arrival_time_s, r.prompt_tokens + r.generated_tokens, r.e2e_slo_s)
                for r in ordered
            ),
            state.now_s,
            state.total_kv_blocks * state.block_size_tokens,
            self.starvation_slo_frac,
            self.admission_mode,
        )
        if due is None:
            return ordered
        if not self.can_admit(due, state.free_kv_blocks, len(state.running), state):
            if weight >= 1:
                return []
            self.reserved = ceil(weight * self.required_initial_blocks(due, state))
            return [r for r in ordered if r is not due]
        return [due, *(r for r in ordered if r is not due)]

    def admission_block_reserve(self, state):
        return super().admission_block_reserve(state) + self.reserved

    def __init__(self, *, admission_mode="hard", **kwargs):
        if admission_mode not in ADMISSION_MODES or (
            admission_mode != "hard" and self.name != "guarded_v4_table"
        ):
            raise ValueError("Invalid calibrated admission mode")
        self.admission_mode = admission_mode
        self.reserved = 0
        super().__init__(**kwargs)
        self.guard = guard_for(self.name)


class OnlineGuardedV4(TableGuardedV4):
    name = "guarded_v4_online"


class PageGuardedV4(OnlineGuardedV4):
    name = "guarded_v4_page"

    def required_initial_blocks(self, req, state):
        return max(
            1, ceil((req.prompt_tokens - req.cached_prefix_tokens) / state.block_size_tokens)
        )

    def admission_block_reserve(self, state):
        return 0

    def can_admit(self, req, free_blocks, num_running, state):
        return (
            num_running < state.max_num_seqs
            and self.required_initial_blocks(req, state) + num_running <= free_blocks
        )


class HybridGuardedV4(OnlineGuardedV4):
    name = "guarded_v4_hybrid"

    def admission_block_reserve(self, state):
        return max(len(state.running), super().admission_block_reserve(state))
