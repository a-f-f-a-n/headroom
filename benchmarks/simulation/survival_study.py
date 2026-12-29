"""Historical held-mode-out prediction and paired scheduler interventions."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean

from benchmarks.simulation.ablate import features, fit, historical
from benchmarks.simulation.sweep import simulate, write
from headroom.metrics.collector import is_slo_met
from headroom.schedulers import HeadroomAdaptiveV2Policy
from headroom.schedulers.survival import SurvivalEstimator
from headroom.workloads.generator import WorkloadConfig, generate_workload


@lru_cache
def models(mode):
    train = [r for r in historical() if r["workload_mode"] != mode]
    means = {
        c: mean(r["output_tokens"] for r in train if r["workload_class"] == c)
        for c in {r["workload_class"] for r in train}
    }
    fallback = mean(r["output_tokens"] for r in train)
    return fit(train), SurvivalEstimator(train), means, fallback


def accuracy():
    rows = historical()
    for mode, size in sorted({(r["workload_mode"], r["model"]) for r in rows}):
        ridge, km, means, fallback = models(mode)
        for g in (0, 32, 128, 256, 512):
            test = [
                r
                for r in rows
                if r["workload_mode"] == mode and r["model"] == size and r["output_tokens"] > g
            ]
            if not test:
                continue
            errors = []
            for r in test:
                c = r["workload_class"]
                actual = r["output_tokens"] - g
                estimates = (
                    max(1, means.get(c, fallback) - g),
                    max(1, ridge.predict_one(features(r)) - g),
                    km.remaining(c, g),
                )
                errors.append([abs(pred - actual) for pred in estimates])
            yield dict(
                mode=mode,
                model=size,
                g=g,
                n=len(test),
                censored=sum(r["censored"] for r in test),
                **dict(
                    zip(
                        ("class_mean", "ridge", "survival"),
                        map(mean, zip(*errors, strict=True)),
                        strict=True,
                    )
                ),
            )


def trial(job):
    mode, seed, blocks = job
    specs = generate_workload(
        WorkloadConfig(category=mode, num_requests=40, arrival_rate_rps=3, seed=seed)
    )
    ridge, km, means, fallback = models(mode)
    trials = []
    for name, predictor in [
        ("baseline", None),
        ("class_mean", lambda r: means.get(r.workload_class, fallback)),
        ("ridge", ridge.predict_for_view),
        ("survival", km.predict_for_view),
    ]:
        policy = HeadroomAdaptiveV2Policy(output_predictor=predictor)
        result = simulate(specs, blocks, policy)
        hits = sum(map(is_slo_met, result.records))
        trials.append(
            dict(
                mode=mode,
                seed=seed,
                blocks=blocks,
                policy=name,
                hits=hits,
                n=len(specs),
                goodput=hits / result.total_time_s,
                failed=sum(r.status != "completed" for r in result.records),
                preemptions=sum(r.num_preemptions for r in result.records),
            )
        )
    return trials


if __name__ == "__main__":
    write(Path("experiments/survival_accuracy.csv"), list(accuracy()))
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = product(
            ["heterogeneous", "regime_shift", "memory_constrained"], range(801, 811), (96, 192)
        )
        write(
            Path("experiments/survival_scheduling.csv"),
            [r for batch in pool.map(trial, jobs) for r in batch],
        )
