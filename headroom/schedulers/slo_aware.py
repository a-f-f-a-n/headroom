"""SLO-aware scheduling policies: EDF, LSTF, and Cascade-inspired latency budget."""

from __future__ import annotations

from headroom.schedulers.base import SchedulerPolicy
from headroom.types import EngineState, RequestView


class EDFPolicy(SchedulerPolicy):
    """Earliest-Deadline-First based on per-request E2E SLO deadline."""

    name = "edf"
    oracle = False
    guarantees_no_starvation = True

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        return sorted(
            candidates,
            key=lambda r: (r.arrival_time_s + r.e2e_slo_s, r.arrival_time_s, r.request_id),
        )

    def order_running_for_batch(
        self, running: list[RequestView], state: EngineState
    ) -> list[RequestView]:
        return sorted(
            running,
            key=lambda r: (r.arrival_time_s + r.e2e_slo_s, r.arrival_time_s, r.request_id),
        )


class LSTFPolicy(SchedulerPolicy):
    """Least-Slack-Time-First using non-oracle estimated remaining service time."""

    name = "lstf"
    oracle = False
    guarantees_no_starvation = False

    def __init__(self, est_prefill_tok_s: float = 4000.0, est_decode_tok_s: float = 55.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.est_prefill_tok_s = est_prefill_tok_s
        self.est_decode_tok_s = est_decode_tok_s

    def _slack_s(self, req: RequestView, now_s: float) -> float:
        deadline = req.arrival_time_s + req.e2e_slo_s
        rem_prefill = req.remaining_prompt_tokens / self.est_prefill_tok_s
        rem_decode = self.estimate_output_tokens(req) / self.est_decode_tok_s
        return (deadline - now_s) - (rem_prefill + rem_decode)

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        return sorted(
            candidates,
            key=lambda r: (self._slack_s(r, state.now_s), r.arrival_time_s, r.request_id),
        )

    def order_running_for_batch(
        self, running: list[RequestView], state: EngineState
    ) -> list[RequestView]:
        return sorted(
            running,
            key=lambda r: (self._slack_s(r, state.now_s), r.arrival_time_s, r.request_id),
        )


class CascadeBudgetPolicy(SchedulerPolicy):
    """Simplified single-GPU adaptation of Cascade's latency-budget scheduler (arXiv:2608.06557).

    Continuously computes ``budget = SLO - elapsed - estimated_remaining_service``.
    - Prioritizes requests with *small positive* latency budget (salvageable).
    - Deprioritizes requests whose budget is deeply negative (already missed SLO)
      so they don't starve salvageable requests — while applying an aging floor
      for fairness across length classes.
    - Omits Cascade's multi-tier HBM/DRAM/SSD KV prefetching (single-GPU HBM only).
    """

    name = "cascade_budget"
    oracle = False
    guarantees_no_starvation = True

    def __init__(
        self,
        est_prefill_tok_s: float = 4000.0,
        est_decode_tok_s: float = 55.0,
        uncertainty_margin: float = 1.15,
        starvation_threshold_s: float = 8.0,
        **kwargs,
    ) -> None:
        super().__init__(starvation_threshold_s=starvation_threshold_s, **kwargs)
        self.est_prefill_tok_s = est_prefill_tok_s
        self.est_decode_tok_s = est_decode_tok_s
        self.uncertainty_margin = uncertainty_margin

    def latency_budget_s(self, req: RequestView, now_s: float) -> float:
        elapsed = max(0.0, now_s - req.arrival_time_s)
        uncached_prefill = max(0, req.prompt_tokens - max(req.prefilled_tokens, req.cached_prefix_tokens))
        est_rem = (
            uncached_prefill / self.est_prefill_tok_s
            + self.estimate_output_tokens(req) / self.est_decode_tok_s
        ) * self.uncertainty_margin
        return req.e2e_slo_s - elapsed - est_rem

    def _priority_key(self, req: RequestView, now_s: float) -> tuple[int, float, float, str]:
        age = max(0.0, now_s - req.arrival_time_s)
        if self.starvation_threshold_s is not None and age >= self.starvation_threshold_s:
            return (0, -age, req.arrival_time_s, req.request_id)
        budget = self.latency_budget_s(req, now_s)
        if budget >= 0.0:
            # Salvageable: smallest positive budget goes first.
            return (1, budget, req.arrival_time_s, req.request_id)
        # Already over budget: run behind salvageable work, ordered by least-overdue.
        return (2, -budget, req.arrival_time_s, req.request_id)

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        return sorted(candidates, key=lambda r: self._priority_key(r, state.now_s))

    def order_running_for_batch(
        self, running: list[RequestView], state: EngineState
    ) -> list[RequestView]:
        return sorted(running, key=lambda r: self._priority_key(r, state.now_s))

    def select_preemption_victim(
        self, running: list[RequestView], state: EngineState
    ) -> RequestView | None:
        if not running:
            return None
        # Preempt the request with the largest positive slack (can best absorb delay).
        return max(running, key=lambda r: (self.latency_budget_s(r, state.now_s), r.kv_blocks))
