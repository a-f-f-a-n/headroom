"""Exploratory load sensitivity on fixed v2 lengths. No new GPU measurements."""

from dataclasses import replace
from pathlib import Path

from benchmarks.analysis.deadlines import read
from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.reports.regression_tables import read_csv
from benchmarks.simulation.guarded_replay import (
    V2,
    GuardedReplay,
    HeadroomAdaptiveV2Policy,
    ReplayCost,
    Samples,
    score,
)
from benchmarks.simulation.mixed import metrics
from benchmarks.simulation.sweep import write
from headroom.simulator.engine import DiscreteEventSimulator


def load_sweep():
    samples = Samples(read_csv("steps.csv"))
    for archive, prefix in [("regression", "factor"), ("boundary", "eval")]:
        for _, job, rows in read(Path("results/gpu_" + archive), prefix):
            if job["policy"] != V2:
                continue
            seed = job["seed"]
            for rate in (4, 5, 6, 7, 8):
                specs = [
                    replace(r, arrival_time_s=r.arrival_time_s * job["rate"] / rate)
                    for r in _records_to_specs(rows)
                ]
                for factory in (HeadroomAdaptiveV2Policy, GuardedReplay):
                    cost = ReplayCost(samples, 10 * seed, 1)
                    result = DiscreteEventSimulator(cost).run(specs, factory())
                    stats = metrics(result.records, result.total_time_s)
                    yield dict(
                        seed=seed,
                        rate=rate,
                        policy=factory.name,
                        **score(result.records),
                        **{
                            k: stats[k]
                            for k in (
                                "goodput",
                                "ttft95",
                                "miss_ttft",
                                "miss_tpot",
                                "failed",
                                "preemptions",
                            )
                        },
                    )


if __name__ == "__main__":
    write(Path("experiments/guarded_load.csv"), list(load_sweep()))
