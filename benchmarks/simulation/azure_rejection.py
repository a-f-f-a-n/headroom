"""Opt-in impossibility screen. All rates use every offered request."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from benchmarks.simulation.sweep import write
from benchmarks.simulation.transfer import window
from headroom.metrics.collector import is_slo_met
from headroom.schedulers import make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator


def paired(job):
    index, rate, blocks = job
    specs = window("azure", index, rate)
    rows = []
    for reject in (False, True):
        cfg = SimulatorConfig(
            **json.loads(Path("configs/sim_t4_qwen3_0_6b_roofline.json").read_text())
        )
        cfg.total_kv_blocks = blocks
        cfg.batch_construction = "vllm_exact"
        cfg.reject_unrecoverable = reject
        result = DiscreteEventSimulator(cfg).run(specs, make_policy("guarded_v4"))
        if sorted(r.request_id for r in result.records) != sorted(s.request_id for s in specs):
            raise ValueError("Incomplete trial")
        for cohort in ["all", "short", "long"]:
            group = [
                r
                for r in result.records
                if cohort == "all" or (r.prompt_tokens >= 1024) == (cohort == "long")
            ]
            hits = sum(map(is_slo_met, group))
            rejected = sum(r.error == "rejected_unrecoverable" for r in group)
            rows.append(
                dict(
                    window=index,
                    rate=rate,
                    blocks=blocks,
                    reject=int(reject),
                    cohort=cohort,
                    offered=len(group),
                    hits=hits,
                    rejected=rejected,
                    other_failed=sum(r.status != "completed" for r in group) - rejected,
                    preemptions=sum(r.num_preemptions for r in group),
                    goodput=hits / result.total_time_s,
                    seconds=result.total_time_s,
                )
            )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = product(range(10), [1, 2, 4], [128, 384])
        write(
            Path("experiments/azure_rejection.csv"),
            [r for pair in pool.map(paired, jobs) for r in pair],
        )
