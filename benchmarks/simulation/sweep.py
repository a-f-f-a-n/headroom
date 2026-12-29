"""Paired finite-window load experiment. See docs/protocol.md."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from benchmarks.simulation.traces import azure
from headroom.metrics.collector import compute_metrics, is_slo_met
from headroom.schedulers import make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator

POLICIES = ["fcfs", "nested_wait", "pascal_phase", "headroom_adaptive_v2"]
RATES = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 1, 1.5, 2, 4, 8]


def simulate(specs, blocks, policy):
    cfg = SimulatorConfig(**json.loads(Path("configs/sim_t4_qwen3_0_6b_roofline.json").read_text()))
    cfg.total_kv_blocks = blocks
    result = DiscreteEventSimulator(cfg).run(specs, policy)
    if sorted(r.request_id for r in specs) != sorted(r.request_id for r in result.records):
        raise ValueError("Incomplete replay")
    return result


def measure(specs, result):
    start, end = specs[10].arrival_time_s, specs[50].arrival_time_s
    span = end - start
    rows = result.records
    cohort = [r for r in rows if start <= r.arrival_time_s < end]

    def pending(t):
        return sum(
            r.arrival_time_s < t
            and (r.first_scheduled_time_s is None or r.first_scheduled_time_s >= t)
            and r.completion_time_s >= t
            for r in rows
        )

    m = compute_metrics(cohort, result.policy_name, "azure", True, span)
    departures = [r for r in rows if start <= r.completion_time_s < end and r.status == "completed"]
    good = [r for r in departures if is_slo_met(r)]
    return dict(
        n=len(cohort),
        offered=len(cohort) / span,
        admitted=sum(
            r.first_scheduled_time_s is not None and start <= r.first_scheduled_time_s < end
            for r in rows
        )
        / span,
        completed=len(departures) / span,
        goodput=len(good) / span,
        token_goodput=sum(r.output_tokens for r in good) / span,
        growth=pending(end) - pending(start),
        attainment=m.slo_attainment_rate,
        failures=sum(r.status != "completed" for r in rows),
        starved=m.starvation_count,
        preemptions=m.total_preemptions,
        recomputed=m.recomputed_tokens_total,
        peak_kv=result.peak_kv_occupancy,
        mean_kv=result.mean_kv_occupancy,
        ttft50=m.ttft_p50_s,
        ttft95=m.ttft_p95_s,
        ttft99=m.ttft_p99_s,
        ttfat95=m.ttfat_p95_s,
        tpot95=m.tpot_p95_s,
    )


def run(job):
    window, blocks, rate, name = job
    specs = azure(window, rate)
    return dict(
        window=window,
        blocks=blocks,
        rate=rate,
        policy=name,
        **measure(specs, simulate(specs, blocks, make_policy(name))),
    )


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def main():
    jobs = product(range(5, 10), [192, 384], RATES, POLICIES)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, jobs))
    write(Path("experiments/sweep.csv"), rows)


if __name__ == "__main__":
    main()
