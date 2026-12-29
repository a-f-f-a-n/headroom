"""Paired CPU stress and capacity checks. See docs/v4_expansion.md."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random

from benchmarks.analysis.deadlines import read
from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.simulation.guarded_replay import V4, ReplayCost, Samples, read_csv
from benchmarks.simulation.mixed import V2, metrics, workload
from benchmarks.simulation.sweep import write
from benchmarks.simulation.transfer import window
from headroom.metrics.collector import is_slo_met
from headroom.schedulers import make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.workloads.generator import WorkloadConfig, generate_workload

POLICIES = ("fcfs", "nested_wait", "pascal_phase", "cascade_budget", V2, V4, "no_growth")
MODELS = ("0_6", "1_7")
RATES = (2, 4, 6, 8, 12, 16)


def run(job):
    name, seed, model, blocks, policy = job
    if name == "dynamic":
        specs = workload(seed, name, 4)
    elif name in ("azure", "burst"):
        specs = window(name, seed - 910, 2)
    else:
        specs = generate_workload(
            WorkloadConfig(category=name, seed=seed, num_requests=30, arrival_rate_rps=4)
        )
    cfg = SimulatorConfig(
        **json.loads(Path(f"configs/sim_t4_qwen3_{model}b_roofline.json").read_text())
    )
    cfg.total_kv_blocks = blocks
    scheduler = (
        make_policy(V4, predict_growth=False) if policy == "no_growth" else make_policy(policy)
    )
    sim = DiscreteEventSimulator(cfg).run(specs, scheduler)
    rows = sim.records
    if sorted(x.request_id for x in specs) != sorted(x.request_id for x in rows):
        raise ValueError("Missing requests")
    out = dict(
        workload=name,
        seed=seed,
        model=model,
        blocks=blocks,
        policy=policy,
        overhead_pct=100 * sim.total_scheduler_overhead_s / sim.total_time_s,
        peak=sim.peak_kv_occupancy,
        **metrics(rows, sim.total_time_s),
    )
    for cls in ("interactive", "long_context", "reasoning", "shared_prefix"):
        group = [r for r in rows if r.workload_class == cls and name not in ("azure", "burst")]
        out[cls] = len(group)
        out[cls + "_hits"] = sum(map(is_slo_met, group))
    return out


def capacity(job):
    seed, rate, policy = job
    samples = Samples(read_csv("steps.csv"))
    population = [
        r
        for _, j, rows in read(Path("results/gpu_boundary"), "eval")
        if j["policy"] == V2
        for r in rows
    ]
    rng = Random(seed)
    chosen = rng.sample(population, 384)
    specs = [
        replace(x, request_id=f"{x.request_id}-{i}", arrival_time_s=(i + rng.random() / 2) / rate)
        for i, x in enumerate(_records_to_specs(chosen))
    ]
    sim = DiscreteEventSimulator(ReplayCost(samples, seed, 1)).run(specs, make_policy(policy))

    def outstanding(t):
        return sum(r.arrival_time_s < t <= r.completion_time_s for r in sim.records)

    middle = [r for r in sim.records if 96 / rate <= r.arrival_time_s < 288 / rate]
    if len(middle) != 192 or len(sim.records) != 384:
        raise ValueError("Bad cohort")
    growth = outstanding(288 / rate) - outstanding(96 / rate)
    hits = sum(map(is_slo_met, middle))
    failed = sum(r.status != "completed" for r in sim.records)
    return dict(
        seed=seed,
        rate=rate,
        policy=policy,
        growth=growth,
        hits=hits,
        n=len(middle),
        failed=failed,
        passed=int(not failed and growth <= 1 and hits >= 0.9 * len(middle)),
        goodput=sum(map(is_slo_met, sim.records)) / sim.total_time_s,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = product(range(910, 913), RATES, (V2, V4))
        write(Path("experiments/v4_capacity.csv"), list(pool.map(capacity, jobs)))
        for group, names, sizes in [
            ("synthetic", ("dynamic", "shared_prefix", "bursty", "memory_constrained"), (64, 192)),
            ("public", ("azure", "burst"), (128, 384)),
        ]:
            jobs = product(names, range(910, 913), MODELS, sizes, POLICIES)
            write(Path(f"experiments/v4_{group}.csv"), list(pool.map(run, jobs)))
