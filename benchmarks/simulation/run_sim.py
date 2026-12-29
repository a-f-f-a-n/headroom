"""Reproducible multi-policy CPU simulator benchmark suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from headroom.metrics.collector import (
    AggregateMetrics,
    compute_metrics,
    save_records_jsonl,
    save_summary_csv,
)
from headroom.schedulers import POLICY_REGISTRY, make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.workloads.generator import WORKLOAD_CATEGORIES, WorkloadConfig, generate_workload

DEFAULT_POLICIES = [
    "fcfs",
    "rr",
    "skip_join_mlfq",
    "edf",
    "lstf",
    "cascade_budget",
    "kv_cache_aware",
    "nested_wait",
    "pascal_phase",
    "headroom_adaptive",
    "srpt_oracle",
]


def run_benchmark_suite(
    output_dir: str | Path = "results/sim",
    sim_config_path: str | Path | None = None,
    policies: list[str] | None = None,
    workloads: list[str] | None = None,
    num_requests: int = 80,
    arrival_rate_rps: float = 3.0,
    seeds: list[int] | None = None,
) -> list[AggregateMetrics]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if sim_config_path is not None:
        cfg_path = Path(sim_config_path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Simulator config not found: {cfg_path}")
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        sim_cfg = SimulatorConfig(**cfg_data)
    else:
        sim_cfg = SimulatorConfig(
            name="l4_constrained_kv",
            total_kv_blocks=640,
            max_num_seqs=48,
            max_num_batched_tokens=1024,
        )

    sim = DiscreteEventSimulator(sim_cfg)
    policy_list = policies or DEFAULT_POLICIES
    workload_list = workloads or list(WORKLOAD_CATEGORIES)
    seed_list = seeds or [42]

    all_metrics: list[AggregateMetrics] = []

    for wname in workload_list:
        for seed in seed_list:
            # Tune arrival rate for memory_constrained so KV pressure is realistic
            rate = arrival_rate_rps * (0.45 if wname == "memory_constrained" else 1.0)
            if wname == "interactive":
                rate = arrival_rate_rps * 1.4
            wcfg = WorkloadConfig(
                category=wname,
                num_requests=num_requests,
                arrival_rate_rps=rate,
                seed=seed,
                reasoning_fraction=0.40 if wname in ("heterogeneous", "bursty") else 0.35,
            )
            requests = generate_workload(wcfg)

            for pname in policy_list:
                policy = make_policy(pname)
                res = sim.run(requests, policy)
                m = compute_metrics(
                    records=res.records,
                    policy_name=pname,
                    workload=f"{wname}_s{seed}",
                    is_simulated=True,
                    makespan_s=res.total_time_s,
                    peak_kv_occupancy=res.peak_kv_occupancy,
                    mean_kv_occupancy=res.mean_kv_occupancy,
                    scheduler_overhead_ms=res.total_scheduler_overhead_s * 1000.0,
                    oracle=res.oracle,
                )
                all_metrics.append(m)
                if seed == seed_list[0]:
                    save_records_jsonl(res.records, out / "records" / f"{wname}__{pname}.jsonl")

    save_summary_csv(all_metrics, out / "summary.csv")
    (out / "summary.json").write_text(
        json.dumps(
            {
                "is_simulated": True,
                "simulator_config": sim_cfg.to_dict(),
                "policies": policy_list,
                "workloads": workload_list,
                "seeds": seed_list,
                "results": [m.to_dict() for m in all_metrics],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Headroom CPU simulator benchmarks.")
    parser.add_argument("--output-dir", default="results/sim")
    parser.add_argument("--sim-config", default=None)
    parser.add_argument("--num-requests", type=int, default=80)
    parser.add_argument("--arrival-rate", type=float, default=3.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument("--workloads", nargs="+", default=list(WORKLOAD_CATEGORIES))
    args = parser.parse_args()

    for p in args.policies:
        if p not in POLICY_REGISTRY:
            raise SystemExit(f"Unknown policy: {p}")

    metrics = run_benchmark_suite(
        output_dir=args.output_dir,
        sim_config_path=args.sim_config,
        policies=args.policies,
        workloads=args.workloads,
        num_requests=args.num_requests,
        arrival_rate_rps=args.arrival_rate,
        seeds=args.seeds,
    )
    print(f"Wrote {len(metrics)} simulated runs to {args.output_dir}/summary.csv and summary.json")


if __name__ == "__main__":
    main()
