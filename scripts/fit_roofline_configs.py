"""Fit roofline simulator configs from M9 batch-sweep results and M5 prefill slopes."""

from __future__ import annotations

import json
from pathlib import Path

from headroom.simulator.calibration import fit_roofline_from_batch_sweep
from headroom.simulator.config import SimulatorConfig


def _fit_one(sweep_path: Path, base_cfg_path: Path, out_path: Path) -> None:
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    base_dict = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    base_cfg = SimulatorConfig(**base_dict)

    valid_points = [p for p in sweep["sweep_points"] if "median_step_ms" in p]
    fit = fit_roofline_from_batch_sweep(
        sweep_points=valid_points,
        base_config=base_cfg,
        prefill_ms_per_token=base_cfg.prefill_ms_per_token,
        step_overhead_s=base_cfg.step_overhead_s,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fit.config.to_dict(), indent=2), encoding="utf-8")
    print(
        f"Fitted {out_path.name} from {fit.num_points} points: "
        f"weight_read={fit.fitted_weight_read_ms:.3f}ms, "
        f"decode_marg={fit.fitted_decode_marginal_ms_per_token:.4f}ms/tok, "
        f"attn={fit.fitted_attn_ms_per_1k_kv_tokens:.4f}ms/1kKV, "
        f"step_MAE={fit.step_mae_ms:.3f}ms ({fit.step_mean_rel_err * 100:.2f}% rel err)"
    )


def main() -> None:
    _fit_one(
        Path("results/gpu_m9/roofline_bench_06b.json"),
        Path("configs/sim_t4_qwen3_0_6b_calibrated.json"),
        Path("configs/sim_t4_qwen3_0_6b_roofline.json"),
    )
    _fit_one(
        Path("results/gpu_m9/roofline_bench_17b.json"),
        Path("configs/sim_t4_qwen3_1_7b_calibrated.json"),
        Path("configs/sim_t4_qwen3_1_7b_roofline.json"),
    )


if __name__ == "__main__":
    main()
