"""Non-oracle admission-time output-length predictor (pure NumPy ridge regression).

Designed for sub-millisecond inference inside a scheduler and strict deduplication
across policies by request key. Repeated templates may still cross splits.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from headroom.types import RequestView, WorkloadClass

CLASS_ORDER: tuple[str, ...] = (
    WorkloadClass.INTERACTIVE.value,
    WorkloadClass.REASONING.value,
    WorkloadClass.SHARED_PREFIX.value,
    WorkloadClass.LONG_CONTEXT.value,
)


def extract_prompt_features(
    prompt_tokens: int,
    workload_class: str,
    enable_thinking: bool = False,
    metadata: dict[str, Any] | None = None,
) -> np.ndarray:
    """Build strictly admission-time feature vector for output-length prediction."""
    meta = metadata or {}
    pf = meta.get("prompt_features") or {}
    one_hot = [1.0 if workload_class == c else 0.0 for c in CLASS_ORDER]
    p_tok = max(1, int(prompt_tokens))
    return np.array(
        [
            float(np.log1p(p_tok)),
            float(p_tok) / 1000.0,
            *one_hot,
            1.0 if enable_thinking else 0.0,
            float(np.log1p(max(0, int(pf.get("word_count", 0))))),
            float(np.log1p(max(0, int(pf.get("digit_count", 0))))),
            float(max(0, int(pf.get("question_marks", 0)))),
            1.0 if pf.get("has_math_cue") else 0.0,
        ],
        dtype=float,
    )


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0

    def _ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j)
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        return ranks

    rx = _ranks(x)
    ry = _ranks(y)
    rx = rx - np.mean(rx)
    ry = ry - np.mean(ry)
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(rx * ry) / denom)


@dataclass
class PredictorCVReport:
    num_samples: int
    n_folds: int
    mae_tokens: float
    median_ae_tokens: float
    r2_log_space: float
    spearman_rho: float
    mean_pred_latency_us: float


class RidgeOutputLengthPredictor:
    """Closed-form Ridge regressor predicting ``log1p(output_tokens)``."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._bias: float = 0.0
        self._weights: np.ndarray | None = None

    def fit(self, X: np.ndarray, y_tokens: np.ndarray) -> RidgeOutputLengthPredictor:
        X = np.asarray(X, dtype=float)
        y_log = np.log1p(np.maximum(1.0, np.asarray(y_tokens, dtype=float)))
        self._mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self._std = np.where(std > 1e-8, std, 1.0)
        Xs = (X - self._mean) / self._std
        self._bias = float(np.mean(y_log))
        yc = y_log - self._bias
        d = Xs.shape[1]
        reg = self.alpha * np.eye(d, dtype=float)
        self._weights = np.linalg.solve(Xs.T @ Xs + reg, Xs.T @ yc)
        return self

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        if self._weights is None or self._mean is None or self._std is None:
            raise RuntimeError("Predictor has not been fitted.")
        Xs = (np.asarray(X, dtype=float) - self._mean) / self._std
        y_log = self._bias + Xs @ self._weights
        y_log = np.clip(y_log, np.log1p(8.0), np.log1p(4096.0))
        return np.expm1(y_log)

    def predict_one(self, features: np.ndarray) -> float:
        return float(self.predict_batch(features.reshape(1, -1))[0])

    def predict_for_view(self, req: RequestView) -> float:
        is_thinking = req.workload_class == WorkloadClass.REASONING
        feats = extract_prompt_features(
            prompt_tokens=req.prompt_tokens,
            workload_class=req.workload_class.value,
            enable_thinking=is_thinking,
            metadata=req.metadata or None,
        )
        return max(8.0, self.predict_one(feats))


def load_deduplicated_real_traces(result_dirs: list[Path]) -> list[dict[str, Any]]:
    """Load real GPU records and deduplicate identical prompts by (model, mode, seed, req_id)."""
    seen: set[tuple[str, str, int, str]] = set()
    rows: list[dict[str, Any]] = []

    for root in result_dirs:
        if not root.exists():
            continue
        for rec_file in sorted(root.rglob("records.jsonl")):
            summary_file = rec_file.parent / "summary.json"
            if not summary_file.exists():
                continue
            try:
                meta = json.loads(summary_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            run_cfg = meta.get("config", {})
            model = str(run_cfg.get("model", ""))
            mode = str(run_cfg.get("workload_mode", ""))
            if mode == "calibration":
                continue
            seed = int(run_cfg.get("seed", 0))
            from headroom.metrics.collector import load_records_jsonl

            for rec in load_records_jsonl(rec_file):
                if rec.is_simulated or rec.status != "completed" or rec.output_tokens <= 0:
                    continue
                key = (model, mode, seed, rec.request_id)
                if key in seen:
                    continue
                seen.add(key)
                kind = rec.workload_class if rec.workload_class in ("reasoning", "long_context") else "interactive"
                limit = run_cfg.get("max_tokens_" + kind)
                finish = rec.metadata.get("finish_reason")
                censored = finish == "length" or bool(rec.metadata.get("truncated")) or (
                    finish is None and limit is not None and rec.output_tokens >= limit
                )
                rows.append(
                    {
                        "model": model,
                        "workload_mode": mode,
                        "seed": seed,
                        "request_id": rec.request_id,
                        "workload_class": rec.workload_class,
                        "prompt_tokens": rec.prompt_tokens,
                        "output_tokens": rec.output_tokens,
                        "censored": censored,
                        "enable_thinking": bool(rec.metadata.get("enable_thinking", rec.workload_class == "reasoning")),
                        "metadata": rec.metadata,
                    }
                )
    return rows


def cross_validate_ridge(
    rows: list[dict[str, Any]],
    n_folds: int = 5,
    alpha: float = 1.0,
    seed: int = 42,
) -> tuple[RidgeOutputLengthPredictor, PredictorCVReport]:
    """Run deterministic k-fold CV on deduplicated real traces and return full-fit model + report."""
    if len(rows) < n_folds:
        raise ValueError(f"Need at least {n_folds} rows for {n_folds}-fold CV, got {len(rows)}")

    X = np.vstack(
        [
            extract_prompt_features(
                prompt_tokens=r["prompt_tokens"],
                workload_class=r["workload_class"],
                enable_thinking=r["enable_thinking"],
                metadata=r.get("metadata"),
            )
            for r in rows
        ]
    )
    y = np.array([float(r["output_tokens"]) for r in rows], dtype=float)

    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    folds = np.array_split(idx, n_folds)

    preds = np.zeros_like(y)
    t_pred_total = 0.0
    for f_idx in range(n_folds):
        val_idx = folds[f_idx]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
        model = RidgeOutputLengthPredictor(alpha=alpha).fit(X[tr_idx], y[tr_idx])
        t0 = time.perf_counter()
        preds[val_idx] = model.predict_batch(X[val_idx])
        t_pred_total += time.perf_counter() - t0

    abs_err = np.abs(preds - y)
    y_log = np.log1p(y)
    p_log = np.log1p(np.maximum(1.0, preds))
    ss_res = float(np.sum((y_log - p_log) ** 2))
    ss_tot = float(np.sum((y_log - np.mean(y_log)) ** 2))
    r2_log = 1.0 - (ss_res / max(1e-12, ss_tot))

    full_model = RidgeOutputLengthPredictor(alpha=alpha).fit(X, y)
    report = PredictorCVReport(
        num_samples=len(rows),
        n_folds=n_folds,
        mae_tokens=float(np.mean(abs_err)),
        median_ae_tokens=float(np.median(abs_err)),
        r2_log_space=float(r2_log),
        spearman_rho=_spearman_corr(y, preds),
        mean_pred_latency_us=(t_pred_total / max(1, len(rows))) * 1e6,
    )
    return full_model, report
