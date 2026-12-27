"""Base scheduler policy interface separating ordering, admission, batching, and preemption."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from headroom.types import EngineState, RequestPhase, RequestView


def blocks_for_tokens(num_tokens: int, block_size_tokens: int) -> int:
    """Number of KV cache blocks needed for ``num_tokens``."""
    if num_tokens <= 0:
        return 0
    return math.ceil(num_tokens / max(1, block_size_tokens))


@dataclass
class BatchPlan:
    """Decisions emitted by a scheduler for a single engine iteration."""

    admit_ids: list[str] = field(default_factory=list)
    preempt_ids: list[str] = field(default_factory=list)
    prefill_chunks: dict[str, int] = field(default_factory=dict)
    decode_ids: list[str] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)


class SchedulerPolicy:
    """Modular iteration-level LLM scheduler interface.

    Subclasses can override individual mechanisms independently:
    - ``order_waiting``: priority ordering for waiting/preempted requests
    - ``admission_block_reserve``: proactive KV-cache safety margin
    - ``can_admit``: admission control check
    - ``select_preemption_victim``: eviction victim choice under KV pressure
    - ``build_batch``: prefill chunking & decode batch construction
    - ``on_request_complete``: hook for online estimators (non-oracle learning)
    """

    name: str = "base"
    oracle: bool = False
    supports_chunked_prefill: bool = True
    guarantees_no_starvation: bool = False

    def __init__(
        self,
        chunked_prefill: bool = True,
        prefill_chunk_size: int | None = None,
        admission_reserve_frac: float = 0.0,
        starvation_threshold_s: float | None = None,
    ) -> None:
        self.chunked_prefill = chunked_prefill
        self.prefill_chunk_size = prefill_chunk_size
        self.admission_reserve_frac = admission_reserve_frac
        self.starvation_threshold_s = starvation_threshold_s
        # Simple online EWMA output-length estimator keyed by workload class
        self._class_output_ewma: dict[str, float] = {
            "interactive": 64.0,
            "reasoning": 512.0,
            "shared_prefix": 96.0,
            "long_context": 128.0,
        }
        self._ewma_alpha: float = 0.2

    def estimate_output_tokens(self, req: RequestView) -> float:
        """Estimate remaining output tokens without peeking at ground truth."""
        if self.oracle and req.oracle_target_output_tokens is not None:
            return float(max(1, req.oracle_target_output_tokens - req.generated_tokens))
        base = self._class_output_ewma.get(req.workload_class.value, 128.0)
        # If the request has already generated past our mean, add a conservative tail margin.
        if req.generated_tokens >= base:
            return float(max(32.0, 0.5 * req.generated_tokens))
        return float(max(8.0, base - req.generated_tokens))

    def on_request_complete(self, req: RequestView, output_tokens: int) -> None:
        """Update online non-oracle estimators from completed requests."""
        key = req.workload_class.value
        prev = self._class_output_ewma.get(key, float(output_tokens))
        self._class_output_ewma[key] = (
            (1.0 - self._ewma_alpha) * prev + self._ewma_alpha * float(output_tokens)
        )

    def record_grants(self, plan: BatchPlan) -> None:
        """Observe the final plan after capacity checks and preemptions."""

    def on_step_complete(
        self,
        dt_s: float,
        num_prefill_tokens: int,
        num_decode_tokens: int,
        num_preemptions: int = 0,
    ) -> None:
        """Optional hook called after each engine step for online speed/pressure estimation."""

    def on_prefill_start(self, req: RequestView, state: EngineState) -> None:
        """Optional hook called when a request starts prefilling."""

    def order_waiting(self, candidates: list[RequestView], state: EngineState) -> list[RequestView]:
        """Return waiting/preempted candidates ordered highest-priority first."""
        return sorted(candidates, key=lambda r: (r.arrival_time_s, r.request_id))

    def admission_block_reserve(self, state: EngineState) -> int:
        """Number of KV blocks held in reserve before admitting new requests."""
        if self.admission_reserve_frac <= 0.0:
            return 0
        return int(math.floor(state.total_kv_blocks * self.admission_reserve_frac))

    def required_initial_blocks(self, req: RequestView, state: EngineState) -> int:
        """KV blocks needed to admit ``req`` for its first chunk/token."""
        first_chunk = req.remaining_prompt_tokens
        if self.chunked_prefill:
            budget = self.prefill_chunk_size or state.max_num_batched_tokens
            first_chunk = min(first_chunk, max(1, budget))
        needed_tokens = max(1, req.prefilled_tokens + first_chunk)
        return blocks_for_tokens(needed_tokens, state.block_size_tokens)

    def can_admit(
        self,
        req: RequestView,
        free_blocks: int,
        num_running: int,
        state: EngineState,
    ) -> bool:
        """Default feasibility check for admitting a candidate request."""
        if num_running >= state.max_num_seqs:
            return False
        need = self.required_initial_blocks(req, state)
        reserve = self.admission_block_reserve(state)
        # Progress safeguard: never deadlock an empty engine.
        if num_running == 0:
            return need <= free_blocks
        return need <= max(0, free_blocks - reserve)

    def select_preemption_victim(
        self, running: list[RequestView], state: EngineState
    ) -> RequestView | None:
        """Default LIFO victim selection (matches unmodified vLLM's newest-first rule)."""
        if not running:
            return None
        return max(running, key=lambda r: (r.arrival_time_s, r.request_id))

    def order_running_for_batch(
        self, running: list[RequestView], state: EngineState
    ) -> list[RequestView]:
        """Priority order for already-running requests inside a batch."""
        return sorted(running, key=lambda r: (r.arrival_time_s, r.request_id))

    def build_batch(self, state: EngineState) -> BatchPlan:
        """Construct the iteration's batch plan: admits, prefill chunks, and decodes."""
        plan = BatchPlan()
        free_blocks = state.free_kv_blocks
        running = list(state.running)
        running_count = len(running)

        # 1. Decide admissions from preempted + waiting pool
        pool = list(state.preempted) + list(state.waiting)
        ordered_pool = self.order_waiting(pool, state)
        admitted_views: list[RequestView] = []
        for req in ordered_pool:
            if self.can_admit(req, free_blocks, running_count, state):
                plan.admit_ids.append(req.request_id)
                admitted_views.append(req)
                free_blocks -= self.required_initial_blocks(req, state)
                running_count += 1

        # 2. Allocate token budget: decode-first (stall-free) when chunked prefill is on
        token_budget = state.max_num_batched_tokens
        ordered_running = self.order_running_for_batch(running, state)

        for req in ordered_running:
            if req.remaining_prompt_tokens > 0:
                continue
            if req.phase in (RequestPhase.REASONING, RequestPhase.ANSWERING) and token_budget > 0:
                plan.decode_ids.append(req.request_id)
                token_budget -= 1

        # 3. Schedule prefill chunks (continuing running prefills first, then new admits)
        continuing_prefills = [r for r in ordered_running if r.remaining_prompt_tokens > 0]
        prefill_queue = continuing_prefills + admitted_views
        for req in prefill_queue:
            if token_budget <= 0:
                break
            rem = req.remaining_prompt_tokens
            if not req.prefilled_tokens and req.cached_prefix_tokens:
                rem = max(1, rem - req.cached_prefix_tokens)
            if rem <= 0:
                continue
            if self.chunked_prefill:
                cap = min(token_budget, self.prefill_chunk_size or token_budget)
                chunk = min(rem, max(1, cap))
            else:
                if rem > token_budget:
                    if not plan.prefill_chunks and not plan.decode_ids:
                        chunk = token_budget  # progress safeguard
                    else:
                        continue
                else:
                    chunk = rem
            plan.prefill_chunks[req.request_id] = chunk
            token_budget -= chunk

        return plan
