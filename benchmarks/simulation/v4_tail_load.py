"""Longer sensitivity check, keeping every arrival and all scoring deadlines."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random

from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.simulation.sweep import write
from benchmarks.simulation.v4_tail import V2, V4, StressCost, TrialPolicy, cases, donors, measure
from headroom.schedulers import make_policy
from headroom.simulator.engine import DiscreteEventSimulator


def run(job):
    seed, rate, condition, kind = job
    rng = Random(seed)
    rows = [r for s in range(805, 809) for r in cases()[s]]
    rng.shuffle(rows)
    specs = [
        replace(r, request_id=f"{r.request_id}-{i}", arrival_time_s=(i + rng.random() / 2) / rate)
        for i, r in enumerate(_records_to_specs(rows))
    ]
    if len(specs) != 384:
        raise ValueError("Expected 384 requests")
    policy = make_policy(kind) if kind in (V2, V4) else TrialPolicy(kind, 640)
    cost = StressCost(donors(condition == "legacy"), seed, condition)
    result = DiscreteEventSimulator(cost).run(specs, policy)
    if len(result.records) != len(specs):
        raise ValueError("Missing observations")
    stats = measure(result.records)

    def outstanding(t):
        return sum(r.arrival_time_s < t <= r.completion_time_s for r in result.records)

    growth = outstanding(288 / rate) - outstanding(96 / rate)
    return dict(
        seed=seed,
        rate=rate,
        condition=condition,
        kind=kind,
        growth=growth,
        **stats,
        joint=int(stats["p95"] < 300 and stats["hits"] >= 0.99 * stats["n"]),
    )


if __name__ == "__main__":
    jobs = product(
        range(941, 946), [5, 5.5, 6], ["nominal", "slow", "legacy"], [V2, V4, "fixed", "credit"]
    )
    with ProcessPoolExecutor(max_workers=4) as pool:
        write(Path("experiments/v4_tail_load.csv"), list(pool.map(run, jobs, chunksize=3)))
