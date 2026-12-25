"""Calibrate simulator white-box cost model from real GPU benchmark records."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from headroom.simulator.config import SimulatorConfig
from headroom.types import RequestRecord


@dataclass
class CalibrationResult:
    config: SimulatorConfig
    num_records: int
    ttft_mae_s: float
    e2e_mae_s: float
    fitted_step_overhead_s: float
    fitted_prefill_ms_per_token: float
    fitted_decode_ms_per_token: float


def fit_cost_model_from_records(
    records: list[RequestRecord],
    base_config: SimulatorConfig,
    drop_first_if_outlier: bool = True,
) -> CalibrationResult:
    """Fit simple linear prefill/decode parameters using non-negative least squares.

    Uses real GPU records (where ``is_simulated`` is False) to update:
    - ``step_overhead_s``
    - ``prefill_ms_per_token``
    - ``decode_ms_per_token``

    When ``drop_first_if_outlier`` is True and at least 6 valid records exist,
    drops the first record only if its TTFT exceeds ``3.0 * median(ttft)`` to
    prevent a cold-start Triton JIT spike from skewing the linear intercept.
    """
    valid = [
        r
        for r in records
        if r.status == "completed"
        and r.ttft_s is not None
        and r.e2e_latency_s is not None
        and r.output_tokens >= 2
    ]
    if drop_first_if_outlier and len(valid) >= 6:
        med_ttft = float(np.median([r.ttft_s for r in valid]))
        if valid[0].ttft_s > 3.0 * max(1e-4, med_ttft):
            valid = valid[1:]
    if len(valid) < 3:
        raise ValueError(f"Need at least 3 valid completed records to calibrate, got {len(valid)}")

    # Fit TTFT ≈ overhead + prefill_slope * uncached_prompt_tokens
    X_p = np.array(
        [[1.0, max(1, r.prompt_tokens - r.cached_prefix_tokens)] for r in valid],
        dtype=float,
    )
    y_p = np.array([r.ttft_s for r in valid], dtype=float)
    coef_p, *_ = np.linalg.lstsq(X_p, y_p, rcond=None)
    overhead_s = float(max(0.0005, coef_p[0]))
    prefill_s_per_tok = float(max(1e-6, coef_p[1]))

    # Fit decode time ≈ decode_slope * (output_tokens - 1)
    decode_durs = np.array(
        [max(1e-5, r.e2e_latency_s - r.ttft_s) for r in valid], dtype=float
    )
    decode_toks = np.array([max(1, r.output_tokens - 1) for r in valid], dtype=float)
    decode_s_per_tok = float(max(1e-5, np.dot(decode_durs, decode_toks) / np.dot(decode_toks, decode_toks)))

    pred_ttft = overhead_s + prefill_s_per_tok * X_p[:, 1]
    pred_e2e = pred_ttft + decode_s_per_tok * decode_toks
    actual_e2e = np.array([r.e2e_latency_s for r in valid], dtype=float)

    fitted = SimulatorConfig(
        **{
            **base_config.to_dict(),
            "name": f"{base_config.name}_calibrated",
            "calibrated": True,
            "step_overhead_s": round(overhead_s, 6),
            "prefill_ms_per_token": round(prefill_s_per_tok * 1000.0, 5),
            "decode_ms_per_token": round(decode_s_per_tok * 1000.0, 5),
        }
    )
    return CalibrationResult(
        config=fitted,
        num_records=len(valid),
        ttft_mae_s=float(np.mean(np.abs(pred_ttft - y_p))),
        e2e_mae_s=float(np.mean(np.abs(pred_e2e - actual_e2e))),
        fitted_step_overhead_s=overhead_s,
        fitted_prefill_ms_per_token=prefill_s_per_tok * 1000.0,
        fitted_decode_ms_per_token=decode_s_per_tok * 1000.0,
    )
