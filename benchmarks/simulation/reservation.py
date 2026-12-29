"""Match admission modes on the same public CPU windows and service budgets."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.simulation.service_windows import workload
from benchmarks.simulation.sweep import write
from benchmarks.simulation.transfer import SOURCES
from headroom.engine.policy_config import ADMISSION_MODES
from headroom.metrics.collector import is_slo_met
from headroom.schedulers import make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator


def run(job):
    source, index, rate, blocks, mode = job
    specs = list(workload(source, index, rate))
    cfg = SimulatorConfig(**json.loads(Path("configs/sim_t4_qwen3_0_6b_roofline.json").read_text()))
    cfg.batch_construction = "vllm_exact"
    cfg.total_kv_blocks = blocks
    policy = make_policy("guarded_v4_table", admission_mode=mode)
    result = DiscreteEventSimulator(cfg).run(specs, policy)
    records = result.records
    if sorted(r.request_id for r in records) != sorted(r.request_id for r in specs):
        raise ValueError("Incomplete replay")

    def tail(rows):
        times = [r.ttft_s for r in rows if r.ttft_s is not None]
        return 1000 * np.percentile(times, 95) if times else None

    long = [r for r in records if r.workload_class == "long_context"]
    hits = sum(map(is_slo_met, records))
    return dict(
        source=source,
        window=index,
        rate=rate,
        blocks=blocks,
        mode=mode,
        n=len(records),
        hits=hits,
        long_hits=sum(map(is_slo_met, long)),
        failed=sum(r.status != "completed" for r in records),
        missing=sum(r.ttft_s is None for r in records),
        ttft_ms=tail(records),
        long_ttft_ms=tail(long),
        goodput=hits / result.total_time_s,
        preemptions=sum(r.num_preemptions for r in records),
    )


if __name__ == "__main__":
    jobs = product(SOURCES, range(1, 10), (0.5, 2), (192, 384), ADMISSION_MODES)
    with ProcessPoolExecutor(max_workers=4) as pool:
        write(Path("experiments/reservation.csv"), list(pool.map(run, jobs)))
