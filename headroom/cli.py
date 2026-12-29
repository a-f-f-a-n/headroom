"""Local experiment and report tools."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from headroom.metrics.collector import compute_metrics, save_records_jsonl
from headroom.profiling.trace import TraceWriter
from headroom.schedulers import POLICY_REGISTRY, make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.workloads.generator import WORKLOAD_CATEGORIES, WorkloadConfig, generate_workload


def demo(args):
    cfg = SimulatorConfig(**json.loads(args.config.read_text()))
    workload = WorkloadConfig(
        category=args.workload,
        num_requests=args.requests,
        seed=args.seed,
        arrival_rate_rps=args.rate,
    )
    specs = generate_workload(workload)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in args.policies:
        directory = args.output / name
        with TraceWriter(directory / "trace.jsonl") as trace:
            result = DiscreteEventSimulator(cfg).run(specs, make_policy(name), trace)
            for t, usage in result.kv_occupancy_timeline:
                trace.log("step", t, kv_usage=usage, policy=name)
        save_records_jsonl(result.records, directory / "records.jsonl")
        metrics = compute_metrics(
            result.records, name, args.workload, True, result.total_time_s, oracle=result.oracle
        )
        payload = dict(
            metrics=metrics.to_dict(),
            config=cfg.to_dict(),
            workload=asdict(workload),
            monotonic_origin_s=0,
        )
        (directory / "summary.json").write_text(json.dumps(payload, indent=2))
        print(name, metrics.num_completed, "completed,", metrics.slo_goodput_rps, "compliant req/s")


def main():
    commands = {
        "benchmark": "benchmarks.pilot",
        "sweep": "benchmarks.simulation.sweep",
        "report": "benchmarks.reports.frontier",
        "audit": "benchmarks.analysis.audit",
    }
    if len(sys.argv) > 1 and sys.argv[1] in commands:
        from importlib import import_module

        mod = import_module(commands[sys.argv.pop(1)])
        return mod.main()
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    for name in commands:
        sub.add_parser(name)
    p = sub.add_parser("simulate")
    p.add_argument("--config", type=Path, default=Path("configs/sim_constrained_kv.json"))
    p.add_argument(
        "--policies",
        nargs="+",
        choices=sorted(POLICY_REGISTRY),
        default=["fcfs", "nested_wait", "headroom_adaptive_v2"],
    )
    p.add_argument("--workload", choices=WORKLOAD_CATEGORIES, default="heterogeneous")
    p.add_argument("--rate", type=float, default=5)
    p.add_argument("--requests", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=demo)
    from headroom.viewer import visualize

    p = sub.add_parser("visualize")
    p.add_argument("directories", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=visualize)

    def compare(args):
        from benchmarks.pilot import compare as diff

        differences = diff(args.left, args.right)
        print(json.dumps({"divergent_request_ids": differences}))
        return int(bool(differences))

    p = sub.add_parser("compare")
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.set_defaults(func=compare)
    args = parser.parse_args()
    return args.func(args)
