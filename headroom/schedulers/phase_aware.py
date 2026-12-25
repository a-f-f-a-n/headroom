"""PASCAL-inspired single-GPU phase-aware scheduler for reasoning LLMs (arXiv:2602.11530)."""

from __future__ import annotations

from headroom.schedulers.base import SchedulerPolicy
from headroom.types import EngineState, RequestPhase, RequestView


class PascalPhaseAwarePolicy(SchedulerPolicy):
    """Single-GPU intra-instance adaptation of PASCAL.

    - High-priority queue: requests in the reasoning phase (protects TTFAT from
      head-of-line blocking and preemption).
    - Low-priority queue: answering-phase requests (time-shared round-robin) plus
      runaway reasoning requests exceeding ``reasoning_demotion_tokens``.
    - Multi-instance migration at ``</think>`` is omitted on single-GPU runs.
    """

    name = "pascal_phase"
    oracle = False
    guarantees_no_starvation = True

    def __init__(
        self,
        reasoning_demotion_tokens: int = 1024,
        token_quantum: int = 256,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.reasoning_demotion_tokens = reasoning_demotion_tokens
        self.token_quantum = token_quantum

    def _is_high_priority(self, req: RequestView) -> bool:
        if req.in_reasoning_phase:
            return req.generated_tokens < self.reasoning_demotion_tokens
        # Interactive requests without a reasoning trace also need fast TTFT.
        if req.phase in (RequestPhase.WAITING, RequestPhase.PREFILL, RequestPhase.PREEMPTED):
            return True
        return False

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        return sorted(
            candidates,
            key=lambda r: (0 if self._is_high_priority(r) else 1, r.last_run_time_s, r.arrival_time_s, r.request_id),
        )

    def order_running_for_batch(
        self, running: list[RequestView], state: EngineState
    ) -> list[RequestView]:
        return sorted(
            running,
            key=lambda r: (0 if self._is_high_priority(r) else 1, r.quantum_used_tokens, r.last_run_time_s, r.request_id),
        )

    def select_preemption_victim(
        self, running: list[RequestView], state: EngineState
    ) -> RequestView | None:
        if not running:
            return None
        # Protect reasoning-phase requests; prefer evicting answering-phase or demoted requests.
        return max(
            running,
            key=lambda r: (
                0 if self._is_high_priority(r) else 1,
                r.kv_blocks,
                r.arrival_time_s,
            ),
        )
