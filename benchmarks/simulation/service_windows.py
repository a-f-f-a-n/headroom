"""CPU sensitivity screen with explicit SLOs on public traffic windows."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.simulation.sweep import write
from benchmarks.simulation.transfer import SOURCES, window
from headroom.engine.service import ServiceTargets
from headroom.metrics.collector import is_slo_met
from headroom.schedulers import make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.types import WorkloadClass


def workload(source, index, rate):
    for spec in window(source, index, rate):
        category = (
            WorkloadClass.LONG_CONTEXT if spec.prompt_tokens >= 1024 else WorkloadClass.INTERACTIVE
        )
        targets = ServiceTargets.from_item({"workload_class": category})
        yield replace(
            spec,
            workload_class=category,
            ttft_slo_s=targets.ttft_slo_s,
            ttfat_slo_s=targets.ttfat_slo_s,
            tpot_slo_s=targets.tpot_slo_s,
            e2e_slo_s=targets.e2e_slo_s,
        )


def run(job):
    source, index, rate, blocks = job
    specs = list(workload(source, index, rate))
    for_policy = []
    for policy in ("fcfs", "guarded_v4_table"):
        cfg = SimulatorConfig(
            **json.loads(Path("configs/sim_t4_qwen3_0_6b_roofline.json").read_text())
        )
        cfg.batch_construction = "vllm_exact"
        cfg.total_kv_blocks = blocks
        result = DiscreteEventSimulator(cfg).run(specs, make_policy(policy))
        records = result.records
        if sorted(r.request_id for r in records) != sorted(r.request_id for r in specs):
            raise ValueError("Incomplete replay")
        latencies = [r.ttft_s for r in records if r.ttft_s is not None]
        hits = sum(map(is_slo_met, records))
        long = [r for r in records if r.workload_class == "long_context"]
        for_policy.append(
            dict(
                source=source,
                window=index,
                rate=rate,
                blocks=blocks,
                policy=policy,
                offered=len(records),
                hits=hits,
                long_offered=len(long),
                long_hits=sum(map(is_slo_met, long)),
                goodput=hits / result.total_time_s,
                ttft_p95_ms=1000 * np.percentile(latencies, 95) if latencies else None,
                missing_ttft=len(records) - len(latencies),
                failed=sum(r.status != "completed" for r in records),
                preemptions=sum(r.num_preemptions for r in records),
            )
        )
    return for_policy


if __name__ == "__main__":
    jobs = product(SOURCES, range(1, 10), (0.5, 2), (192, 384))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write(
            Path("experiments/service_windows.csv"),
            [r for pair in pool.map(run, jobs) for r in pair],
        )
