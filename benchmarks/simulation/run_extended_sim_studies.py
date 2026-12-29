"""Run M11 CPU studies using roofline-calibrated configs:

1. Output-length prediction study:
   - 5-fold CV of RidgeOutputLengthPredictor on deduplicated real Qwen3 traces
   - Roofline simulator comparison across FCFS, NestedWAIT, headroom_adaptive_v2 (EWMA),
     headroom_adaptive_v2 + trained ridge predictor, synthetic log-normal noise sweep
     (sigma in {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0}), and srpt_oracle (oracle=True)
2. Non-stationary regime-shift simulator study:
   - 5 seeds on regime_shift under both Qwen3-0.6B and Qwen3-1.7B roofline configs,
     reporting overall and per-phase (Phase 1/2/3) SLO attainment, goodput, preemptions,
     and Jain's fairness.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from headroom.metrics.collector import compute_metrics
from headroom.schedulers import make_policy
from headroom.schedulers.adaptive import HeadroomAdaptiveV2Policy
from headroom.schedulers.predictor import cross_validate_ridge, load_deduplicated_real_traces
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.types import RequestView
from headroom.workloads.generator import WorkloadConfig, generate_workload


def _load_cfg(path: Path) -> SimulatorConfig:
    return SimulatorConfig(**json.loads(path.read_text(encoding="utf-8")))


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=float)
    return {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr)), 4)}


def _per_phase_slo(records) -> dict[str, float]:
    buckets: dict[int, list[float]] = {1: [], 2: [], 3: []}
    for r in records:
        ph = r.metadata.get("regime_phase")
        if ph in buckets:
            e2e = r.e2e_latency_s
            ok = 1.0 if (r.status == "completed" and e2e is not None and e2e <= r.e2e_slo_s) else 0.0
            buckets[int(ph)].append(ok)
    return {
        f"phase_{p}": round(float(np.mean(v)), 4) if v else 0.0
        for p, v in buckets.items()
    }


def run_length_prediction_study(
    sim_cfg: SimulatorConfig,
    trace_dirs: list[Path],
    out_path: Path,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> dict[str, Any]:
    rows = load_deduplicated_real_traces(trace_dirs)
    cv_summary: dict[str, Any] = {"num_dedup_samples": len(rows)}
    predictor = None
    if len(rows) >= 15:
        n_folds = min(5, max(2, len(rows) // 10))
        predictor, report = cross_validate_ridge(rows, n_folds=n_folds, alpha=1.0, seed=42)
        cv_summary.update(
            {
                "n_folds": report.n_folds,
                "mae_tokens": round(report.mae_tokens, 2),
                "median_ae_tokens": round(report.median_ae_tokens, 2),
                "r2_log_space": round(report.r2_log_space, 4),
                "spearman_rho": round(report.spearman_rho, 4),
                "mean_pred_latency_us": round(report.mean_pred_latency_us, 2),
            }
        )

    sim_results: dict[str, Any] = {}
    for wcat, arr_rate in (("memory_constrained", 2.2), ("heterogeneous", 3.0)):
        entries: list[dict[str, Any]] = []

        def _eval(
            label: str,
            policy_factory,
            oracle: bool = False,
            synthetic_sigma: float | None = None,
            _wcat: str = wcat,
            _arr_rate: float = arr_rate,
        ) -> dict[str, Any]:
            slos, goodputs, prees, fairs, ttfts = [], [], [], [], []
            for seed in seeds:
                specs = generate_workload(
                    WorkloadConfig(category=_wcat, num_requests=60, arrival_rate_rps=_arr_rate, seed=seed)
                )
                pol = policy_factory(specs, seed)
                res = DiscreteEventSimulator(sim_cfg).run(specs, pol)
                m = compute_metrics(
                    res.records,
                    policy_name=label,
                    workload=_wcat,
                    is_simulated=True,
                    makespan_s=res.total_time_s,
                    peak_kv_occupancy=res.peak_kv_occupancy,
                    mean_kv_occupancy=res.mean_kv_occupancy,
                    oracle=oracle,
                )
                slos.append(m.slo_attainment_rate)
                goodputs.append(m.slo_goodput_tok_per_s)
                prees.append(float(m.total_preemptions))
                fairs.append(m.class_jain_fairness)
                ttfts.append(m.ttft_p95_s)
            return {
                "label": label,
                "oracle": oracle,
                "synthetic_noise_sweep": synthetic_sigma is not None,
                "noise_sigma": synthetic_sigma,
                "slo_attainment": _mean_std(slos),
                "goodput_tok_s": _mean_std(goodputs),
                "preemptions": _mean_std(prees),
                "jains_fairness": _mean_std(fairs),
                "ttft_p95_s": _mean_std(ttfts),
            }

        entries.append(_eval("fcfs", lambda _s, _sd: make_policy("fcfs")))
        entries.append(_eval("nested_wait", lambda _s, _sd: make_policy("nested_wait")))
        entries.append(_eval("headroom_adaptive_v2_ewma", lambda _s, _sd: make_policy("headroom_adaptive_v2")))

        if predictor is not None:
            entries.append(
                _eval(
                    "headroom_adaptive_v2_ridge",
                    lambda _s, _sd: HeadroomAdaptiveV2Policy(output_predictor=predictor.predict_for_view),
                    oracle=False,
                )
            )

        # Synthetic predictor-noise sweep (explicitly labeled synthetic_noise_sweep=True).
        for sigma in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
            def _make_noisy(specs, seed, sig=sigma):
                rng = np.random.default_rng(seed * 997 + int(sig * 100))
                pred_map = {
                    sp.request_id: max(
                        8.0,
                        float(sp.target_output_tokens) * math.exp(float(rng.normal(0.0, sig))),
                    )
                    for sp in specs
                }

                def _pred(req: RequestView, pm=pred_map) -> float:
                    return pm.get(req.request_id, 128.0)

                return HeadroomAdaptiveV2Policy(output_predictor=_pred)

            entries.append(
                _eval(
                    f"v2_noisy_sigma_{sigma:.2f}",
                    _make_noisy,
                    oracle=(sigma == 0.0),
                    synthetic_sigma=sigma,
                )
            )

        entries.append(_eval("srpt_oracle", lambda _s, _sd: make_policy("srpt_oracle"), oracle=True))
        sim_results[wcat] = entries

    payload = {
        "is_simulated": True,
        "sim_config": sim_cfg.name,
        "seeds": list(seeds),
        "real_trace_cv": cv_summary,
        "workloads": sim_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_regime_shift_study(
    configs: dict[str, SimulatorConfig],
    out_path: Path,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> dict[str, Any]:
    policies = ("fcfs", "nested_wait", "pascal_phase", "headroom_adaptive", "headroom_adaptive_v2", "srpt_oracle")
    models_out: dict[str, Any] = {}
    for model_key, cfg in configs.items():
        rows = []
        for pol_name in policies:
            slos, goodputs, prees, fairs = [], [], [], []
            ph_acc: dict[str, list[float]] = {"phase_1": [], "phase_2": [], "phase_3": []}
            for seed in seeds:
                specs = generate_workload(WorkloadConfig(category="regime_shift", num_requests=60, seed=seed))
                pol = make_policy(pol_name)
                res = DiscreteEventSimulator(cfg).run(specs, pol)
                m = compute_metrics(
                    res.records,
                    policy_name=pol_name,
                    workload="regime_shift",
                    is_simulated=True,
                    makespan_s=res.total_time_s,
                    peak_kv_occupancy=res.peak_kv_occupancy,
                    mean_kv_occupancy=res.mean_kv_occupancy,
                    oracle=pol.oracle,
                )
                slos.append(m.slo_attainment_rate)
                goodputs.append(m.slo_goodput_tok_per_s)
                prees.append(float(m.total_preemptions))
                fairs.append(m.class_jain_fairness)
                ph = _per_phase_slo(res.records)
                for k, v in ph.items():
                    ph_acc[k].append(v)
            rows.append(
                {
                    "policy": pol_name,
                    "oracle": pol_name == "srpt_oracle",
                    "slo_attainment": _mean_std(slos),
                    "goodput_tok_s": _mean_std(goodputs),
                    "preemptions": _mean_std(prees),
                    "jains_fairness": _mean_std(fairs),
                    "per_phase_slo": {k: _mean_std(v) for k, v in ph_acc.items()},
                }
            )
        models_out[model_key] = {"sim_config": cfg.name, "policies": rows}

    payload = {"is_simulated": True, "seeds": list(seeds), "models": models_out}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    cfg_06b = _load_cfg(Path("configs/sim_t4_qwen3_0_6b_roofline.json"))
    cfg_17b = _load_cfg(Path("configs/sim_t4_qwen3_1_7b_roofline.json"))
    # Match the constrained 460 MB (62 x 64-token blocks = 3,968 KV tokens) T4 budget from M6/M9/M10.
    cfg_06b_tight = SimulatorConfig(**{**cfg_06b.to_dict(), "name": f"{cfg_06b.name}_62blk", "total_kv_blocks": 62, "max_num_seqs": 24, "enable_prefix_caching": False})
    cfg_17b_tight = SimulatorConfig(**{**cfg_17b.to_dict(), "name": f"{cfg_17b.name}_62blk", "total_kv_blocks": 62, "max_num_seqs": 24, "enable_prefix_caching": False})
    trace_dirs = [Path(p) for p in ("results/gpu_m5", "results/gpu_m6", "results/gpu_m9", "results/gpu_m10")]
    pred_res = run_length_prediction_study(cfg_06b_tight, trace_dirs, Path("results/sim/length_prediction_study.json"))
    print(f"Length prediction CV: {pred_res['real_trace_cv']}")
    reg_res = run_regime_shift_study({"0.6B": cfg_06b_tight, "1.7B": cfg_17b_tight}, Path("results/sim/regime_shift_sim.json"))
    print(f"Regime shift sim completed for models: {list(reg_res['models'])}")


if __name__ == "__main__":
    main()
