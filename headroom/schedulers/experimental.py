"""Simulator-only follow-up. The vLLM adapter does not use this batch planner."""

from headroom.schedulers.adaptive import HeadroomAdaptiveV2Policy
from headroom.schedulers.base import BatchPlan
from headroom.types import EngineState


class AdaptiveV3(HeadroomAdaptiveV2Policy):
    name = "adaptive_v3"

    def __init__(self, *, elastic=True, protect_decode=True, **kwargs):
        super().__init__(**kwargs)
        self.elastic = elastic
        self.protect_decode = protect_decode

    def admission_block_reserve(self, state: EngineState) -> int:
        reserve = super().admission_block_reserve(state)
        return reserve // 2 if self.elastic and self.preempt_pressure < 0.1 else reserve

    def build_batch(self, state: EngineState) -> BatchPlan:
        plan = super().build_batch(state)
        if not self.protect_decode or not plan.decode_ids or not plan.prefill_chunks:
            return plan
        decoding = set(plan.decode_ids)
        target = min(r.tpot_slo_s for r in state.running if r.request_id in decoding)
        slack = target - 1 / self.ewma_decode_tok_s
        budget = max(1, int(slack * self.ewma_prefill_tok_s))
        # Preserve v2's order and decode slots. Defer new admissions without work.
        for key, size in list(plan.prefill_chunks.items()):
            if budget:
                plan.prefill_chunks[key] = min(size, budget)
                budget -= plan.prefill_chunks[key]
            else:
                del plan.prefill_chunks[key]
        plan.admit_ids = [key for key in plan.admit_ids if key in plan.prefill_chunks]
        return plan
