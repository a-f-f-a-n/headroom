"""Memory-aware and KV-cache-aware scheduling policies."""

from __future__ import annotations

from headroom.schedulers.base import SchedulerPolicy
from headroom.types import EngineState, RequestView


class KVCacheAwarePolicy(SchedulerPolicy):
    """Prioritizes requests with reusable prefix cache hits to cut prefill work."""

    name = "kv_cache_aware"
    oracle = False
    guarantees_no_starvation = True

    def __init__(self, cache_hit_weight: float = 2.0, age_weight: float = 0.5, **kwargs) -> None:
        super().__init__(**kwargs)
        self.cache_hit_weight = cache_hit_weight
        self.age_weight = age_weight

    def _score(self, req: RequestView, now_s: float) -> float:
        hit_ratio = req.cached_prefix_tokens / max(1, req.prompt_tokens)
        age = max(0.0, now_s - req.arrival_time_s)
        return self.cache_hit_weight * hit_ratio + self.age_weight * age

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        return sorted(
            candidates,
            key=lambda r: (-self._score(r, state.now_s), r.arrival_time_s, r.request_id),
        )


class NestedWAITPolicy(SchedulerPolicy):
    """Simplified adaptation of Fluid-Guided Nested WAIT (arXiv:2504.11320).

    Gates new admissions using a proactive KV-cache safety buffer and prioritizes
    requests whose KV footprint is smaller relative to remaining memory headroom,
    reducing eviction cascades in near-overloaded regimes.
    """

    name = "nested_wait"
    oracle = False
    guarantees_no_starvation = True

    def __init__(
        self,
        admission_reserve_frac: float = 0.12,
        high_pressure_occupancy: float = 0.78,
        max_new_admission_per_step: int = 4,
        **kwargs,
    ) -> None:
        super().__init__(admission_reserve_frac=admission_reserve_frac, **kwargs)
        self.high_pressure_occupancy = high_pressure_occupancy
        self.max_new_admission_per_step = max_new_admission_per_step

    def admission_block_reserve(self, state: EngineState) -> int:
        # Scale safety buffer up slightly when active decodes already hold many blocks.
        if state.kv_occupancy >= self.high_pressure_occupancy:
            return int(state.total_kv_blocks * min(0.25, self.admission_reserve_frac * 1.5))
        return super().admission_block_reserve(state)

    def can_admit(
        self,
        req: RequestView,
        free_blocks: int,
        num_running: int,
        state: EngineState,
    ) -> bool:
        if num_running >= state.max_num_seqs:
            return False
        need = self.required_initial_blocks(req, state)
        if num_running == 0:
            return need <= free_blocks
        # Include an estimated growth cushion for decode tokens under unknown output length.
        est_growth_blocks = max(
            1,
            int(0.25 * self.estimate_output_tokens(req) / max(1, state.block_size_tokens)),
        )
        reserve = self.admission_block_reserve(state)
        return (need + est_growth_blocks) <= max(0, free_blocks - reserve)

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        if state.kv_occupancy >= self.high_pressure_occupancy:
            # Under high memory pressure, favor smaller prompts to drain quickly.
            return sorted(
                candidates,
                key=lambda r: (r.remaining_prompt_tokens, r.arrival_time_s, r.request_id),
            )
        return sorted(candidates, key=lambda r: (r.arrival_time_s, r.request_id))

    def select_preemption_victim(
        self, running: list[RequestView], state: EngineState
    ) -> RequestView | None:
        if not running:
            return None
        # Productive eviction: prefer high KV footprint with low sunk progress
        # (highest blocks / (1 + generated_tokens)) to relieve pressure cheaply.
        return max(
            running,
            key=lambda r: (r.kv_blocks / (1.0 + 0.05 * r.generated_tokens), r.arrival_time_s),
        )
