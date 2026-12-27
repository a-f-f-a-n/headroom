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
        enable_reasoning_protection: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            admission_reserve_frac=base_reserve_frac if enable_memory_reserve else 0.0,
            starvation_threshold_s=starvation_threshold_s if enable_aging else None,
            **kwargs,
        )
        self.enable_reasoning_protection = enable_reasoning_protection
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
        # Ramp reserve continuously with KV occupancy so low-load latency isn't penalized.
        occ = state.kv_occupancy
        if occ < 0.50:
            frac = 0.0
        elif occ < 0.78:
            frac = self.base_reserve_frac * ((occ - 0.50) / 0.28)
        elif occ < 0.80:
            t = (occ - 0.78) / 0.02
            frac = self.base_reserve_frac + t * (self.max_reserve_frac - self.base_reserve_frac)
        else:
            frac = self.max_reserve_frac
        return int(state.total_kv_blocks * frac)

    def _latency_budget_s(self, req: RequestView, now_s: float) -> float:
        elapsed = max(0.0, now_s - req.arrival_time_s)
        uncached = max(0, req.prompt_tokens - max(req.prefilled_tokens, req.cached_prefix_tokens))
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
            elif self.enable_reasoning_protection and req.in_reasoning_phase and req.generated_tokens < self.reasoning_demotion_tokens:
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
                and self.enable_reasoning_protection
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


class HeadroomAdaptiveV2Policy(HeadroomAdaptivePolicy):
    """Online self-calibrating adaptive scheduler (M9).

    Fixes the three static-prior failure modes observed in M6 on Qwen3-1.7B:
    1. Live EWMA decode/prefill throughput learned via ``on_step_complete`` rather
       than hardcoded model speed constants.
    2. SLO-proportional starvation aging (``starvation_slo_frac * e2e_slo_s``) so
       long-context jobs (22s SLO) do not preempt interactive jobs (5s SLO) at 6s.
    3. Lower base KV reserve boosted only while recent preemptions persist,
       plus a high-KV prompt-size tie-breaker to let short requests slip through.

    Also supports an optional non-oracle ``output_predictor`` callable for M11
    output-length prediction ablation studies.
    """

    name = "headroom_adaptive_v2"
    oracle = False
    guarantees_no_starvation = True

    def __init__(
        self,
        starvation_slo_frac: float = 0.55,
        max_reserve_frac: float = 0.14,
        preempt_reserve_boost: float = 0.06,
        output_predictor=None,
        init_decode_tok_s: float = 60.0,
        init_prefill_tok_s: float = 3500.0,
        **kwargs,
    ) -> None:
        super().__init__(
            max_reserve_frac=max_reserve_frac,
            est_decode_tok_s=init_decode_tok_s,
            est_prefill_tok_s=init_prefill_tok_s,
            **kwargs,
        )
        self.starvation_slo_frac = starvation_slo_frac
        self.preempt_reserve_boost = preempt_reserve_boost
        self.output_predictor = output_predictor
        self.ewma_decode_tok_s = float(init_decode_tok_s)
        self.ewma_prefill_tok_s = float(init_prefill_tok_s)
        self.preempt_pressure = 0.0

    def estimate_output_tokens(self, req: RequestView) -> float:
        if self.output_predictor is not None:
            pred_total = float(self.output_predictor(req))
            if req.generated_tokens >= pred_total:
                return float(max(32.0, 0.5 * req.generated_tokens))
            return float(max(8.0, pred_total - req.generated_tokens))
        return super().estimate_output_tokens(req)

    def on_step_complete(
        self,
        dt_s: float,
        num_prefill_tokens: int,
        num_decode_tokens: int,
        num_preemptions: int = 0,
    ) -> None:
        self.preempt_pressure *= 0.985
        if num_preemptions > 0:
            self.preempt_pressure = min(3.0, self.preempt_pressure + float(num_preemptions))
        if dt_s <= 1e-4 or dt_s > 5.0:
            return
        if num_decode_tokens > 0 and num_prefill_tokens == 0:
            inst_decode = max(5.0, min(250.0, 1.0 / dt_s))
            self.ewma_decode_tok_s = 0.90 * self.ewma_decode_tok_s + 0.10 * inst_decode
            self.est_decode_tok_s = self.ewma_decode_tok_s
        elif num_prefill_tokens >= 64:
            overhead = (
                min(0.5 * dt_s, 1.0 / max(5.0, self.ewma_decode_tok_s))
                if num_decode_tokens > 0
                else 0.0
            )
            eff_dt = max(1e-4, dt_s - overhead)
            inst_prefill = max(500.0, min(25000.0, num_prefill_tokens / eff_dt))
            self.ewma_prefill_tok_s = 0.85 * self.ewma_prefill_tok_s + 0.15 * inst_prefill
            self.est_prefill_tok_s = self.ewma_prefill_tok_s

    def admission_block_reserve(self, state: EngineState) -> int:
        if not self.enable_memory_reserve:
            return 0
        occ = state.kv_occupancy
        if occ < 0.50:
            base = 0.0
        elif occ < 0.78:
            base = self.base_reserve_frac * ((occ - 0.50) / 0.28)
        elif occ < 0.80:
            t = (occ - 0.78) / 0.02
            base = self.base_reserve_frac + t * (self.max_reserve_frac - self.base_reserve_frac)
        else:
            base = self.max_reserve_frac
        boost = (
            self.preempt_reserve_boost * min(1.0, self.preempt_pressure / 2.0)
            if occ >= 0.50
            else 0.0
        )
        return int(state.total_kv_blocks * min(0.25, base + boost))

    def _score(self, req: RequestView, state: EngineState) -> tuple[int, float, float, str]:
        now_s = state.now_s
        age = max(0.0, now_s - req.arrival_time_s)
        slo = max(1.0, req.e2e_slo_s)

        if self.enable_aging and age >= max(2.5, self.starvation_slo_frac * slo):
            return (0, -(age / slo), req.arrival_time_s, req.request_id)

        score = 0.0
        if self.enable_latency_budget:
            budget = self._latency_budget_s(req, now_s)
            if budget >= 0.0:
                score += 10.0 / (0.25 + budget)
            else:
                score -= min(4.0, 0.5 * abs(budget))

        if self.enable_phase_awareness:
            if req.workload_class == WorkloadClass.INTERACTIVE and req.remaining_prompt_tokens > 0:
                score += 3.0
            elif self.enable_reasoning_protection and req.in_reasoning_phase and req.generated_tokens < self.reasoning_demotion_tokens:
                score += 2.0
            elif req.phase == RequestPhase.ANSWERING:
                score -= 0.5

        if self.enable_cache_bonus and req.prompt_tokens > 0:
            score += 2.5 * (req.cached_prefix_tokens / req.prompt_tokens)

        if state.kv_occupancy >= 0.78:
            uncached = max(0, req.remaining_prompt_tokens - req.cached_prefix_tokens)
            score -= min(4.0, 0.004 * uncached)

        if self.enable_aging:
            score += 2.0 * (age / slo)

        return (1, -score, req.arrival_time_s, req.request_id)
