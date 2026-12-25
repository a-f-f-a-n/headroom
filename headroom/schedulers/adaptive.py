"""Headroom adaptive hybrid scheduling policy with ablation toggles."""

from __future__ import annotations

from headroom.schedulers.base import SchedulerPolicy
from headroom.types import EngineState, RequestPhase, RequestView, WorkloadClass


class HeadroomAdaptivePolicy(SchedulerPolicy):
    """Adaptive scheduling policy balancing memory headroom, latency budget, phase, and fairness.

    Each mechanism can be toggled independently for ablation studies:
    - ``enable_memory_reserve``: dynamic KV safety buffer scaled by occupancy (Nested-WAIT-inspired)
    - ``enable_latency_budget``: Cascade-inspired budget urgency for salvageable requests
    - ``enable_phase_awareness``: PASCAL-inspired protection for reasoning/interactive TTFT
    - ``enable_cache_bonus``: prefix-cache reuse score bonus (SGLang/PackServe-inspired)
    - ``enable_aging``: starvation-prevention aging boost
    - ``enable_smart_victim``: anti-thrash preemption victim scoring
    """

    name = "headroom_adaptive"
    oracle = False
    guarantees_no_starvation = True

    def __init__(
        self,
        enable_memory_reserve: bool = True,
        enable_latency_budget: bool = True,
        enable_phase_awareness: bool = True,
        enable_cache_bonus: bool = True,
        enable_aging: bool = True,
        enable_smart_victim: bool = True,
        base_reserve_frac: float = 0.08,
        max_reserve_frac: float = 0.20,
        est_prefill_tok_s: float = 4000.0,
        est_decode_tok_s: float = 55.0,
        uncertainty_margin: float = 1.15,
        starvation_threshold_s: float = 6.0,
        reasoning_demotion_tokens: int = 1024,
        **kwargs,
    ) -> None:
        super().__init__(
            admission_reserve_frac=base_reserve_frac if enable_memory_reserve else 0.0,
            starvation_threshold_s=starvation_threshold_s if enable_aging else None,
            **kwargs,
        )
        self.enable_memory_reserve = enable_memory_reserve
        self.enable_latency_budget = enable_latency_budget
        self.enable_phase_awareness = enable_phase_awareness
        self.enable_cache_bonus = enable_cache_bonus
        self.enable_aging = enable_aging
        self.enable_smart_victim = enable_smart_victim
        self.base_reserve_frac = base_reserve_frac
        self.max_reserve_frac = max_reserve_frac
        self.est_prefill_tok_s = est_prefill_tok_s
        self.est_decode_tok_s = est_decode_tok_s
        self.uncertainty_margin = uncertainty_margin
        self.reasoning_demotion_tokens = reasoning_demotion_tokens

    def admission_block_reserve(self, state: EngineState) -> int:
        if not self.enable_memory_reserve:
            return 0
        # Ramp reserve smoothly with KV occupancy so low-load latency isn't penalized.
        occ = state.kv_occupancy
        if occ < 0.5:
            frac = 0.0
        elif occ < 0.8:
            t = (occ - 0.5) / 0.3
            frac = self.base_reserve_frac * t
        else:
            frac = self.max_reserve_frac
        return int(state.total_kv_blocks * frac)

    def _latency_budget_s(self, req: RequestView, now_s: float) -> float:
        elapsed = max(0.0, now_s - req.arrival_time_s)
        uncached = max(0, req.remaining_prompt_tokens - req.cached_prefix_tokens)
        est_rem = (
            uncached / self.est_prefill_tok_s
            + self.estimate_output_tokens(req) / self.est_decode_tok_s
        ) * self.uncertainty_margin
        return req.e2e_slo_s - elapsed - est_rem

    def _score(self, req: RequestView, state: EngineState) -> tuple[int, float, float, str]:
        now_s = state.now_s
        age = max(0.0, now_s - req.arrival_time_s)

        # Tier 0: starvation protection (fairness guarantee)
        if self.enable_aging and self.starvation_threshold_s is not None and age >= self.starvation_threshold_s:
            return (0, -age, req.arrival_time_s, req.request_id)

        score = 0.0
        # Latency budget urgency
        if self.enable_latency_budget:
            budget = self._latency_budget_s(req, now_s)
            if budget >= 0.0:
                # Tighter positive budget -> higher urgency
                score += 10.0 / (0.25 + budget)
            else:
                # Softly penalize deeply overdue requests so salvageable work finishes
                score -= min(4.0, 0.5 * abs(budget))

        # Phase awareness (PASCAL-inspired)
        if self.enable_phase_awareness:
            if req.workload_class == WorkloadClass.INTERACTIVE and req.remaining_prompt_tokens > 0:
                score += 3.0
            elif req.in_reasoning_phase and req.generated_tokens < self.reasoning_demotion_tokens:
                score += 2.0
            elif req.phase == RequestPhase.ANSWERING:
                score -= 0.5

        # Prefix cache reuse bonus
        if self.enable_cache_bonus and req.prompt_tokens > 0:
            hit_ratio = req.cached_prefix_tokens / req.prompt_tokens
            score += 2.5 * hit_ratio

        # Gentle aging inside tier 1
        if self.enable_aging:
            score += 0.35 * age

        # Lower tuple value = higher priority
        return (1, -score, req.arrival_time_s, req.request_id)

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        return sorted(candidates, key=lambda r: self._score(r, state))

    def order_running_for_batch(
        self, running: list[RequestView], state: EngineState
    ) -> list[RequestView]:
        return sorted(running, key=lambda r: self._score(r, state))

    def select_preemption_victim(
        self, running: list[RequestView], state: EngineState
    ) -> RequestView | None:
        if not running:
            return None
        if not self.enable_smart_victim:
            return super().select_preemption_victim(running, state)

        def victim_cost(req: RequestView) -> float:
            # Higher value = better candidate to evict.
            # Prefer evicting requests that free lots of KV with low recompute/TTFAT loss.
            kv_relief = float(max(1, req.kv_blocks))
            progress_penalty = 1.0 + 0.04 * req.generated_tokens + 0.5 * req.num_preemptions
            phase_protect = 1.6 if (
                self.enable_phase_awareness
                and req.in_reasoning_phase
                and req.generated_tokens < self.reasoning_demotion_tokens
            ) else 1.0
            budget_bonus = 1.0
            if self.enable_latency_budget:
                budget = self._latency_budget_s(req, state.now_s)
                if budget < -0.5:
                    budget_bonus = 1.4  # already missed SLO
                elif budget > 2.0:
                    budget_bonus = 1.25  # plenty of slack
            return (kv_relief * budget_bonus) / (progress_penalty * phase_protect)

        return max(running, key=lambda r: (victim_cost(r), r.arrival_time_s, r.request_id))
