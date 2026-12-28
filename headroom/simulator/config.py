"""Simulator hardware, KV-cache, and white-box iteration latency model config."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class SimulatorConfig:
    """Configuration for the discrete-event LLM inference simulator.

    Default timing parameters represent an uncalibrated starting estimate for
    Qwen3-0.6B on a single NVIDIA L4 GPU; replace them via
    ``calibration.fit_cost_model_from_records`` after real GPU baseline runs.
    """

    name: str = "l4_qwen3_0_6b_uncalibrated"
    model_name: str = "Qwen/Qwen3-0.6B"
    gpu_name: str = "NVIDIA L4 (24GB)"
    calibrated: bool = False

    # KV cache geometry
    total_kv_blocks: int = 1024
    block_size_tokens: int = 16
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 2048
    enable_prefix_caching: bool = True

    batch_construction: str = "legacy"
    # Additional wrapper time only. Keep zero for measured intervals including dispatch.
    native_overhead_s: float = 0.0
    prefix_cache_blocks: int | None = None  # default to total_kv_blocks
    legacy_unbounded_prefix: bool = False
    reject_unrecoverable: bool = False

    # White-box iteration time model (seconds):
    #   dt = step_overhead_s
    #      + prefill_ms_per_token * 1e-3 * num_prefill_tokens
    #      + decode_ms_per_token * 1e-3 * num_decode_tokens
    #      + attn_ms_per_1k_kv_tokens * 1e-3 * (total_kv_tokens_in_batch / 1000)
    #      + pd_interference_factor * (1 if mixed prefill & decode else 0) * num_prefill_tokens * 1e-6
    step_overhead_s: float = 0.0025
    prefill_ms_per_token: float = 0.035
    decode_ms_per_token: float = 0.22
    attn_ms_per_1k_kv_tokens: float = 0.08
    pd_interference_s_per_prefill_tok: float = 0.000012
    preemption_overhead_s: float = 0.001

    # Roofline / sub-linear batch amortization model fields (used when batch_model == "roofline"):
    #   dt = step_overhead_s
    #      + max(weight_read_ms * 1e-3, prefill_ms_per_token * 1e-3 * num_prefill_tokens)
    #      + decode_marginal_ms_per_token * 1e-3 * num_decode_tokens
    #      + attn_ms_per_1k_kv_tokens * 1e-3 * (total_kv_tokens_in_batch / 1000)
    #      + pd_interference_s_per_prefill_tok * num_prefill_tokens (when mixed)
    batch_model: str = "linear"
    weight_read_ms: float = 0.0
    decode_marginal_ms_per_token: float = 0.0

    def estimate_step_time_s(
        self,
        num_prefill_tokens: int,
        num_decode_tokens: int,
        total_kv_tokens_in_batch: int,
    ) -> float:
        if num_prefill_tokens == 0 and num_decode_tokens == 0:
            return 0.0
        if self.batch_model == "roofline":
            weight_s = self.weight_read_ms * 1e-3
            prefill_s = (self.prefill_ms_per_token * 1e-3) * num_prefill_tokens
            decode_marg_s = (self.decode_marginal_ms_per_token * 1e-3) * num_decode_tokens
            kv_scan_s = (self.attn_ms_per_1k_kv_tokens * 1e-3) * (total_kv_tokens_in_batch / 1000.0)
            dt = self.step_overhead_s + max(weight_s, prefill_s) + decode_marg_s + kv_scan_s
            if num_prefill_tokens > 0 and num_decode_tokens > 0:
                dt += self.pd_interference_s_per_prefill_tok * num_prefill_tokens
            return max(1e-5, dt)

        dt = self.step_overhead_s
        dt += (self.prefill_ms_per_token * 1e-3) * num_prefill_tokens
        dt += (self.decode_ms_per_token * 1e-3) * num_decode_tokens
        dt += (self.attn_ms_per_1k_kv_tokens * 1e-3) * (total_kv_tokens_in_batch / 1000.0)
        if num_prefill_tokens > 0 and num_decode_tokens > 0:
            dt += self.pd_interference_s_per_prefill_tok * num_prefill_tokens
        return max(1e-5, dt)

    def to_dict(self) -> dict:
        return asdict(self)
