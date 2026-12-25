"""Baseline scheduling policies: FCFS, Round-Robin, Oracle SJF/SRPT, and FastServe Skip-Join MLFQ."""

from __future__ import annotations

from headroom.schedulers.base import BatchPlan, SchedulerPolicy
from headroom.types import EngineState, RequestPhase, RequestView


class FCFSPolicy(SchedulerPolicy):
    """First-Come, First-Served baseline (matches unmodified vLLM default)."""

    name = "fcfs"
    oracle = False
    guarantees_no_starvation = True

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        # Preempted requests keep original arrival order ahead of newer arrivals.
        return sorted(candidates, key=lambda r: (r.arrival_time_s, r.request_id))


class RoundRobinPolicy(SchedulerPolicy):
    """Fair round-robin ordering by least-recently-run timestamp."""

    name = "rr"
    oracle = False
    guarantees_no_starvation = True

    def __init__(self, quantum_tokens: int = 128, **kwargs) -> None:
        super().__init__(**kwargs)
        self.quantum_tokens = quantum_tokens

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        return sorted(candidates, key=lambda r: (r.last_run_time_s, r.arrival_time_s, r.request_id))

    def order_running_for_batch(
        self, running: list[RequestView], state: EngineState
    ) -> list[RequestView]:
        return sorted(running, key=lambda r: (r.quantum_used_tokens, r.last_run_time_s, r.request_id))


class SJFOraclePolicy(SchedulerPolicy):
    """Oracle Shortest-Job-First using ground-truth total tokens (upper bound only)."""

    name = "sjf_oracle"
    oracle = True
    guarantees_no_starvation = False

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        def key(r: RequestView) -> tuple[float, float, str]:
            out = r.oracle_target_output_tokens or 0
            return (float(r.remaining_prompt_tokens + out), r.arrival_time_s, r.request_id)

        return sorted(candidates, key=key)


class SRPTOraclePolicy(SchedulerPolicy):
    """Oracle Shortest-Remaining-Processing-Time using ground-truth remaining tokens."""

    name = "srpt_oracle"
    oracle = True
    guarantees_no_starvation = False

    def _remaining(self, r: RequestView) -> int:
        out = r.oracle_target_output_tokens or 0
        return r.remaining_prompt_tokens + max(0, out - r.generated_tokens)

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        return sorted(candidates, key=lambda r: (self._remaining(r), r.arrival_time_s, r.request_id))

    def order_running_for_batch(
        self, running: list[RequestView], state: EngineState
    ) -> list[RequestView]:
        return sorted(running, key=lambda r: (self._remaining(r), r.arrival_time_s, r.request_id))

    def select_preemption_victim(
        self, running: list[RequestView], state: EngineState
    ) -> RequestView | None:
        if not running:
            return None
        return max(running, key=lambda r: (self._remaining(r), r.kv_blocks, r.request_id))


class SkipJoinMLFQPolicy(SchedulerPolicy):
    """Simplified single-GPU adaptation of FastServe's Skip-Join MLFQ (NSDI 2026).

    - Uses known prompt length (skip-join) to assign initial priority queue level.
    - Demotes requests when they exceed their level's token quantum.
    - Periodically promotes waiting requests older than ``promotion_wait_s`` to
      prevent starvation.
    - Note: Uses recomputation rather than FastServe's async host-GPU KV swapping.
    """

    name = "skip_join_mlfq"
    oracle = False
    guarantees_no_starvation = True

    def __init__(
        self,
        num_levels: int = 4,
        base_quantum_tokens: int = 64,
        quantum_ratio: float = 2.0,
        promotion_wait_s: float = 4.0,
        **kwargs,
    ) -> None:
        super().__init__(starvation_threshold_s=promotion_wait_s, **kwargs)
        self.num_levels = num_levels
        self.base_quantum_tokens = base_quantum_tokens
        self.quantum_ratio = quantum_ratio
        self.promotion_wait_s = promotion_wait_s

    def _quantum_for_level(self, level: int) -> int:
        return int(self.base_quantum_tokens * (self.quantum_ratio ** level))

    def _initial_level(self, req: RequestView) -> int:
        for lvl in range(self.num_levels):
            if req.prompt_tokens <= self._quantum_for_level(lvl):
                return lvl
        return self.num_levels - 1

    def _effective_level(self, req: RequestView, now_s: float) -> int:
        wait_age = max(0.0, now_s - (req.last_run_time_s or req.arrival_time_s))
        if wait_age >= self.promotion_wait_s:
            return 0  # starvation promotion
        lvl = self._initial_level(req)
        total_work = req.prefilled_tokens + req.generated_tokens
        while lvl < self.num_levels - 1 and total_work > self._quantum_for_level(lvl):
            lvl += 1
        return lvl

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        return sorted(
            candidates,
            key=lambda r: (self._effective_level(r, state.now_s), r.arrival_time_s, r.request_id),
        )

    def order_running_for_batch(
        self, running: list[RequestView], state: EngineState
    ) -> list[RequestView]:
        return sorted(
            running,
            key=lambda r: (self._effective_level(r, state.now_s), r.arrival_time_s, r.request_id),
        )

    def select_preemption_victim(
        self, running: list[RequestView], state: EngineState
    ) -> RequestView | None:
        if not running:
            return None
        return max(
            running,
            key=lambda r: (self._effective_level(r, state.now_s), r.kv_blocks, r.arrival_time_s),
        )

    def build_batch(self, state: EngineState) -> BatchPlan:
        plan = super().build_batch(state)
        for req in state.running:
            if req.phase in (RequestPhase.REASONING, RequestPhase.ANSWERING):
                plan.notes.setdefault(req.request_id, f"mlfq_lvl={self._effective_level(req, state.now_s)}")
        return plan
