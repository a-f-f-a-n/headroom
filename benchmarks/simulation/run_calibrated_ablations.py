"""Run HeadroomAdaptivePolicy component ablations with calibrated simulator config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from headroom.metrics.collector import compute_metrics
from headroom.schedulers.adaptive import HeadroomAdaptivePolicy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.workloads.generator import WorkloadConfig, generate_workload

ABLATION_VARIANTS = [
    ("full_headroom", {}),
    ("no_memory_reserve", {"enable_memory_reserve": False}),
    ("no_smart_victim", {"enable_smart_victim": False}),
    ("no_latency_budget", {"enable_latency_budget": False}),
    ("no_phase_awareness", {"enable_phase_awareness": False}),
    ("no_cache_bonus", {"enable_cache_bonus": False}),
    ("no_aging", {"enable_aging": False}),
]


def run_ablations(
    sim_config_path: str | Path,
    out_path: str | Path = "results/sim/calibrated_ablations.json",
    workloads: list[str] | None = None,
    seeds: list[int] | None = None,
    num_requests: int = 50,
    arrival_rate_rps: float = 1.6,
) -> dict[str, Any]:
    cfg_dict = json.loads(Path(sim_config_path).read_text(encoding="utf-8"))
    # Set a constrained KV block budget so ablations expose memory-pressure tradeoffs.
    cfg_dict["total_kv_blocks"] = min(int(cfg_dict.get("total_kv_blocks", 160)), 140)
    cfg_dict["max_num_seqs"] = min(int(cfg_dict.get("max_num_seqs", 24)), 20)
    sim_cfg = SimulatorConfig(**cfg_dict)
    sim = DiscreteEventSimulator(sim_cfg)

    wlist = workloads or ["heterogeneous", "bursty", "memory_constrained"]
    slist = seeds or [42, 43, 44]
    rows: list[dict[str, Any]] = []

    for wname in wlist:
        rate = arrival_rate_rps * (0.55 if wname == "memory_constrained" else 1.0)
        for seed in slist:
            reqs = generate_workload(
                WorkloadConfig(
                    category=wname,
                    num_requests=num_requests,
                    arrival_rate_rps=rate,
                    seed=seed,
                )
            )
            for label, kw in ABLATION_VARIANTS:
                pol = HeadroomAdaptivePolicy(**kw)
                res = sim.run(reqs, pol)
                m = compute_metrics(
                    res.records,
                    policy_name=label,
                    workload=f"{wname}_s{seed}",
                    is_simulated=True,
                    makespan_s=res.total_time_s,
                    peak_kv_occupancy=res.peak_kv_occupancy,
                    mean_kv_occupancy=res.mean_kv_occupancy,
                    scheduler_overhead_ms=res.total_scheduler_overhead_s * 1000.0,
                )
                rows.append(m.to_dict())

    payload = {
        "is_simulated": True,
        "simulator_config": sim_cfg.to_dict(),
        "workloads": wlist,
        "seeds": slist,
        "variants": [v[0] for v in ABLATION_VARIANTS],
        "results": rows,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-config", default="configs/sim_t4_qwen3_0_6b_calibrated.json")
    parser.add_argument("--out", default="results/sim/calibrated_ablations.json")
    parser.add_argument("--num-requests", type=int, default=50)
    parser.add_argument("--arrival-rate", type=float, default=1.6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    res = run_ablations(
        args.sim_config,
        args.out,
        seeds=args.seeds,
        num_requests=args.num_requests,
        arrival_rate_rps=args.arrival_rate,
    )
    print(f"Wrote {len(res['results'])} ablation runs to {args.out}")


if __name__ == "__main__":
    main()
