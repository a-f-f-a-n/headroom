"""Repeatable low-high-low arrival test. Measure when outstanding burst work clears."""

from dataclasses import replace
from pathlib import Path
from random import Random

from benchmarks.analysis.deadlines import read
from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.reports.regression_tables import read_csv
from benchmarks.simulation.guarded_replay import V2, GuardedReplay, ReplayCost, Samples, score
from benchmarks.simulation.sweep import write
from headroom.schedulers.adaptive import HeadroomAdaptiveV2Policy
from headroom.simulator.engine import DiscreteEventSimulator


def burst_specs(rows, seed):
    specs = _records_to_specs(rows)
    rng = Random(seed)
    rng.shuffle(specs)
    if len(specs) != 96:
        raise ValueError("Expected 96 requests")
    for i, spec in enumerate(specs):
        phase, index = divmod(i, 32)
        offset = (0, 8, 12)[phase]
        rate = (4, 8, 4)[phase]
        yield replace(spec, arrival_time_s=offset + (index + rng.random() / 2) / rate)


def recovery():
    samples = Samples(read_csv("steps.csv"))
    for archive, prefix in [("regression", "factor"), ("boundary", "eval")]:
        for _, job, rows in read(Path("results/gpu_" + archive), prefix):
            if job["policy"] != V2:
                continue
            seed = 10000 + job["seed"]
            specs = list(burst_specs(rows, seed))
            for factory in (HeadroomAdaptiveV2Policy, GuardedReplay):
                sim = DiscreteEventSimulator(ReplayCost(samples, seed, 1)).run(specs, factory())
                if len(sim.records) != 96 or any(r.status != "completed" for r in sim.records):
                    raise ValueError("Incomplete recovery run")
                end = max(r.completion_time_s for r in sim.records if r.arrival_time_s < 12)
                yield dict(
                    seed=seed,
                    policy=factory.name,
                    clear_s=max(0, end - 12),
                    **score(sim.records),
                    goodput=score(sim.records)["hits"] / sim.total_time_s,
                    preemptions=sum(r.num_preemptions for r in sim.records),
                )


if __name__ == "__main__":
    write(Path("experiments/guarded_burst.csv"), list(recovery()))
