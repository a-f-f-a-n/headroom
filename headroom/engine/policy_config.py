"""Engine policy names and immutable-at-startup configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass

ADMISSION_MODES = ("off", "hard", "gradual")
PACED = ("adaptive_v3", "paced_only", "paced_decode_first")
CALIBRATED = ("guarded_v4_table", "guarded_v4_online", "guarded_v4_page", "guarded_v4_hybrid")
GUARDED = ("guarded_v4", "guarded_v4_slack", *CALIBRATED)
V2_POLICIES = ("headroom_adaptive_v2", "elastic_reserve", *GUARDED, *PACED)

SUPPORTED_VLLM_POLICIES = (
    "fcfs_instrumented",
    "nested_wait",
    "pascal_phase",
    "headroom_adaptive",
    *V2_POLICIES,
)


@dataclass
class HeadroomVLLMConfig:
    """Runtime configuration read from environment variables inside EngineCore."""

    policy: str = "headroom_adaptive"
    trace_path: str | None = None
    think_end_token_id: int | None = 151668
    base_reserve_frac: float = 0.08
    max_reserve_frac: float = 0.20
    starvation_threshold_s: float = 6.0
    starvation_slo_frac: float = 0.55
    v2_max_reserve_frac: float = 0.14
    v2_preempt_reserve_boost: float = 0.06
    reasoning_demotion_tokens: int = 512
    est_prefill_tok_s: float = 4000.0
    est_decode_tok_s: float = 100.0
    uncertainty_margin: float = 1.15
    trace_step_interval: int = 5

    admission_mode: str = "hard"

    def __post_init__(self):
        if self.admission_mode not in ADMISSION_MODES:
            raise ValueError("Unknown admission mode")
        if self.admission_mode != "hard" and self.policy != "guarded_v4_table":
            raise ValueError("Admission experiments require calibrated v4")

    @classmethod
    def from_env(cls) -> HeadroomVLLMConfig:
        policy = os.environ.get("HEADROOM_VLLM_POLICY", "headroom_adaptive").strip()
        if policy not in SUPPORTED_VLLM_POLICIES:
            raise ValueError(
                f"Unknown HEADROOM_VLLM_POLICY={policy!r}. Expected one of {SUPPORTED_VLLM_POLICIES}."
            )
        think_raw = os.environ.get("HEADROOM_VLLM_THINK_END_TOKEN_ID", "151668").strip()
        think_id = int(think_raw) if think_raw and think_raw.lower() != "none" else None
        return cls(
            policy=policy,
            admission_mode=os.environ.get("HEADROOM_ADMISSION_MODE", "hard"),
            trace_path=os.environ.get("HEADROOM_VLLM_TRACE_PATH") or None,
            think_end_token_id=think_id,
            base_reserve_frac=float(os.environ.get("HEADROOM_VLLM_BASE_RESERVE_FRAC", "0.08")),
            max_reserve_frac=float(os.environ.get("HEADROOM_VLLM_MAX_RESERVE_FRAC", "0.20")),
            starvation_threshold_s=float(os.environ.get("HEADROOM_VLLM_STARVATION_S", "6.0")),
            starvation_slo_frac=float(os.environ.get("HEADROOM_VLLM_STARVATION_SLO_FRAC", "0.55")),
            v2_max_reserve_frac=float(os.environ.get("HEADROOM_VLLM_V2_MAX_RESERVE_FRAC", "0.14")),
            v2_preempt_reserve_boost=float(
                os.environ.get("HEADROOM_VLLM_V2_PREEMPT_BOOST", "0.06")
            ),
            reasoning_demotion_tokens=int(os.environ.get("HEADROOM_VLLM_REASONING_CAP", "512")),
            est_prefill_tok_s=float(os.environ.get("HEADROOM_VLLM_EST_PREFILL_TOK_S", "4000.0")),
            est_decode_tok_s=float(os.environ.get("HEADROOM_VLLM_EST_DECODE_TOK_S", "100.0")),
            uncertainty_margin=float(os.environ.get("HEADROOM_VLLM_UNCERTAINTY_MARGIN", "1.15")),
            trace_step_interval=int(os.environ.get("HEADROOM_VLLM_TRACE_INTERVAL", "5")),
        )
