"""Core domain types for Headroom scheduling, simulation, and benchmarking."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class WorkloadClass(StrEnum):
    """High-level request category used for metrics, fairness, and SLO targets."""

    INTERACTIVE = "interactive"
    REASONING = "reasoning"
    SHARED_PREFIX = "shared_prefix"
    LONG_CONTEXT = "long_context"


class RequestPhase(StrEnum):
    """Lifecycle phase of an autoregressive LLM request."""

    WAITING = "waiting"
    PREFILL = "prefill"
    REASONING = "reasoning"
    ANSWERING = "answering"
    PREEMPTED = "preempted"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class RequestSpec:
    """Immutable arrival specification for a workload request.

    NOTE: ``target_output_tokens`` and ``reasoning_tokens`` are ground-truth
    values used *by the simulator engine* to advance execution. Realistic
    (non-oracle) schedulers MUST NOT inspect them directly.
    """

    request_id: str
    arrival_time_s: float
    prompt_tokens: int
    target_output_tokens: int
    reasoning_tokens: int = 0
    prefix_group_id: str | None = None
    shared_prefix_tokens: int = 0
    workload_class: WorkloadClass = WorkloadClass.INTERACTIVE
    priority: int = 0
    ttft_slo_s: float = 1.0
    ttfat_slo_s: float | None = None
    tpot_slo_s: float = 0.05
    e2e_slo_s: float = 10.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.prompt_tokens <= 0:
            raise ValueError(f"prompt_tokens must be > 0, got {self.prompt_tokens}")
        if self.target_output_tokens <= 0:
            raise ValueError(f"target_output_tokens must be > 0, got {self.target_output_tokens}")
        if self.reasoning_tokens < 0 or self.reasoning_tokens > self.target_output_tokens:
            raise ValueError(
                f"reasoning_tokens ({self.reasoning_tokens}) must be in [0, {self.target_output_tokens}]"
            )
        if self.shared_prefix_tokens < 0 or self.shared_prefix_tokens > self.prompt_tokens:
            raise ValueError(
                f"shared_prefix_tokens ({self.shared_prefix_tokens}) must be in [0, {self.prompt_tokens}]"
            )


@dataclass
class RequestView:
    """Read-only view of a request exposed to realistic (non-oracle) schedulers.

    Intentionally excludes ground-truth ``target_output_tokens`` and
    ``reasoning_tokens`` so non-oracle policies cannot leak future lengths.
    """

    request_id: str
    arrival_time_s: float
    prompt_tokens: int
    cached_prefix_tokens: int
    prefilled_tokens: int
    generated_tokens: int
    phase: RequestPhase
    workload_class: WorkloadClass
    priority: int
    ttft_slo_s: float
    ttfat_slo_s: float | None
    tpot_slo_s: float
    e2e_slo_s: float
    first_scheduled_time_s: float | None
    first_token_time_s: float | None
    first_answer_token_time_s: float | None
    last_token_time_s: float | None
    kv_blocks: int
    num_preemptions: int
    recomputed_tokens: int
    service_time_s: float
    in_reasoning_phase: bool
    replay_tokens: int = 0
    quantum_used_tokens: int = 0
    last_run_time_s: float = 0.0
    # Strictly None unless the policy explicitly declares oracle=True.
    oracle_target_output_tokens: int | None = None
    oracle_reasoning_tokens: int | None = None
    # Strictly admission-time features (e.g. prompt_features); never future lengths.
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def remaining_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens + self.replay_tokens - self.prefilled_tokens)


@dataclass
class RequestRecord:
    """Per-request timing and resource record emitted by both sim and real GPU runs."""

    request_id: str
    workload_class: str
    arrival_time_s: float
    prompt_tokens: int
    cached_prefix_tokens: int
    output_tokens: int
    reasoning_tokens: int
    first_scheduled_time_s: float | None
    first_token_time_s: float | None
    first_answer_token_time_s: float | None
    completion_time_s: float | None
    token_timestamps_s: list[float] = field(default_factory=list)
    num_preemptions: int = 0
    recomputed_tokens: int = 0
    ttft_slo_s: float = 1.0
    ttfat_slo_s: float | None = None
    tpot_slo_s: float = 0.05
    e2e_slo_s: float = 10.0
    status: str = "completed"
    error: str | None = None
    is_simulated: bool = False
    policy_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def queue_wait_s(self) -> float | None:
        if self.first_scheduled_time_s is None:
            return None
        delta = self.first_scheduled_time_s - self.arrival_time_s
        return delta if math.isfinite(delta) and delta >= 0 else None

    @property
    def ttft_s(self) -> float | None:
        if self.first_token_time_s is None:
            return None
        delta = self.first_token_time_s - self.arrival_time_s
        return delta if math.isfinite(delta) and delta >= 0 else None

    @property
    def ttfat_s(self) -> float | None:
        if (
            self.metadata.get("completed_thinking") is False
            or self.first_answer_token_time_s is None
            or self.first_token_time_s is None
            or self.first_answer_token_time_s < self.first_token_time_s
            or (
                self.completion_time_s is not None
                and self.first_answer_token_time_s > self.completion_time_s
            )
        ):
            return None
        delta = self.first_answer_token_time_s - self.arrival_time_s
        return delta if math.isfinite(delta) and delta >= 0 else None

    @property
    def e2e_latency_s(self) -> float | None:
        if self.completion_time_s is None:
            return None
        delta = self.completion_time_s - self.arrival_time_s
        return delta if math.isfinite(delta) and delta >= 0 else None

    @property
    def tpot_s(self) -> float | None:
        if (
            self.output_tokens <= 1
            or self.first_token_time_s is None
            or self.completion_time_s is None
        ):
            return None
        delta = self.completion_time_s - self.first_token_time_s
        return delta / (self.output_tokens - 1) if math.isfinite(delta) and delta >= 0 else None

    @property
    def itls_s(self) -> list[float]:
        if len(self.token_timestamps_s) < 2:
            return []
        return [
            max(0.0, self.token_timestamps_s[i] - self.token_timestamps_s[i - 1])
            for i in range(1, len(self.token_timestamps_s))
        ]


@dataclass
class EngineState:
    """Snapshot of engine resource state passed to scheduler policies."""

    now_s: float
    total_kv_blocks: int
    used_kv_blocks: int
    block_size_tokens: int
    max_num_seqs: int
    max_num_batched_tokens: int
    enable_prefix_caching: bool
    waiting: list[RequestView]
    running: list[RequestView]
    preempted: list[RequestView]
    cached_prefix_groups: set[str] = field(default_factory=set)

    @property
    def free_kv_blocks(self) -> int:
        return max(0, self.total_kv_blocks - self.used_kv_blocks)

    @property
    def kv_occupancy(self) -> float:
        if self.total_kv_blocks <= 0:
            return 1.0
        return self.used_kv_blocks / self.total_kv_blocks
