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


@dataclass
class RooflineCalibrationResult:
    config: SimulatorConfig
    num_points: int
    step_mae_ms: float
    step_mean_rel_err: float
    fitted_weight_read_ms: float
    fitted_decode_marginal_ms_per_token: float
    fitted_attn_ms_per_1k_kv_tokens: float


def _nnls_small(X: np.ndarray, y: np.ndarray, max_iter: int = 500) -> np.ndarray:
    """Solve min ||X w - y||^2 subject to w >= 0 for small design matrices via projected GD/coordinate descent."""
    n_features = X.shape[1]
    w = np.zeros(n_features, dtype=float)
    # Try exact unconstrained OLS first; if non-negative, it is globally optimal.
    w_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    if np.all(w_ols >= 0.0):
        return w_ols
    col_norms_sq = np.sum(X * X, axis=0)
    for _ in range(max_iter):
        w_prev = w.copy()
        for j in range(n_features):
            if col_norms_sq[j] <= 1e-12:
                w[j] = 0.0
                continue
            resid = y - (X @ w) + X[:, j] * w[j]
            w[j] = max(0.0, float(np.dot(X[:, j], resid) / col_norms_sq[j]))
        if np.max(np.abs(w - w_prev)) < 1e-9:
            break
    return w


def fit_roofline_from_batch_sweep(
    sweep_points: list[dict[str, float]],
    base_config: SimulatorConfig,
    prefill_ms_per_token: float | None = None,
    step_overhead_s: float = 0.0015,
) -> RooflineCalibrationResult:
    """Fit roofline decode parameters from concurrent (batch_size, kv_len, median_step_ms) points.

    Fits:
        median_step_ms ≈ intercept + decode_marginal_ms * B + attn_ms_per_1k_kv * (B * L / 1000.0)
    with non-negative constraints and sets ``weight_read_ms = max(0.5, intercept - step_overhead_ms)``.
    """
    valid = [
        p
        for p in sweep_points
        if p.get("batch_size", 0) >= 1 and p.get("kv_len", 0) >= 1 and p.get("median_step_ms", 0) > 0
    ]
    if len(valid) < 3:
        raise ValueError(f"Need at least 3 valid sweep points for roofline fit, got {len(valid)}")

    X = np.array(
        [
            [
                1.0,
                float(p["batch_size"]),
                float(p["batch_size"]) * float(p["kv_len"]) / 1000.0,
            ]
            for p in valid
        ],
        dtype=float,
    )
    y = np.array([float(p["median_step_ms"]) for p in valid], dtype=float)
    w = _nnls_small(X, y)
    intercept_ms = float(w[0])
    decode_marg_ms = float(w[1])
    attn_ms_per_1k = float(w[2])

    overhead_ms = max(0.0, step_overhead_s * 1000.0)
    eff_overhead_s = step_overhead_s
    if intercept_ms <= overhead_ms + 0.5:
        eff_overhead_s = max(0.0002, (intercept_ms * 0.15) * 1e-3)
        overhead_ms = eff_overhead_s * 1000.0
    weight_read_ms = max(0.5, intercept_ms - overhead_ms)

    cfg_dict = base_config.to_dict()
    cfg_dict.update(
        {
            "name": f"{base_config.name}_roofline",
            "calibrated": True,
            "batch_model": "roofline",
            "step_overhead_s": round(eff_overhead_s, 6),
            "weight_read_ms": round(weight_read_ms, 5),
            "decode_marginal_ms_per_token": round(decode_marg_ms, 5),
            "attn_ms_per_1k_kv_tokens": round(attn_ms_per_1k, 5),
        }
    )
    if prefill_ms_per_token is not None:
        cfg_dict["prefill_ms_per_token"] = round(float(prefill_ms_per_token), 5)
    fitted = SimulatorConfig(**cfg_dict)

    preds = np.array(
        [
            fitted.estimate_step_time_s(
                num_prefill_tokens=0,
                num_decode_tokens=int(p["batch_size"]),
                total_kv_tokens_in_batch=int(p["batch_size"]) * int(p["kv_len"]),
            )
            * 1000.0
            for p in valid
        ],
        dtype=float,
    )
    mae_ms = float(np.mean(np.abs(preds - y)))
    rel_err = float(np.mean(np.abs(preds - y) / np.maximum(1e-3, y)))

    return RooflineCalibrationResult(
        config=fitted,
        num_points=len(valid),
        step_mae_ms=mae_ms,
        step_mean_rel_err=rel_err,
        fitted_weight_read_ms=weight_read_ms,
        fitted_decode_marginal_ms_per_token=decode_marg_ms,
        fitted_attn_ms_per_1k_kv_tokens=attn_ms_per_1k,
    )
