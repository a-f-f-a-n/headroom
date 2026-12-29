"""M16 single-mechanism experiments. Preserve v2 as the production baseline."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.simulation.sweep import simulate, write
from headroom.metrics.collector import compute_metrics
from headroom.schedulers import HeadroomAdaptiveV2Policy, make_policy
from headroom.schedulers.predictor import (
    RidgeOutputLengthPredictor,
    extract_prompt_features,
    load_deduplicated_real_traces,
)
from headroom.workloads.generator import WorkloadConfig, generate_workload


class ElasticReserve(HeadroomAdaptiveV2Policy):
    """Release half of v2's reserve when recent preemption pressure is low."""

    name = "elastic_reserve"

    def admission_block_reserve(self, state):
        baseline = super().admission_block_reserve(state)
        return baseline // 2 if self.preempt_pressure < 0.1 else baseline


def features(row):
    return extract_prompt_features(
        row["prompt_tokens"], row["workload_class"], row["enable_thinking"], row["metadata"]
    )


def fit(rows):
    return RidgeOutputLengthPredictor().fit(
        np.stack(list(map(features, rows))), np.array([r["output_tokens"] for r in rows])
    )


def predictions(rows):
    """Block by mode across all models and seeds. Targets include censored lengths."""
    for mode in sorted({r["workload_mode"] for r in rows}):
        train = [r for r in rows if r["workload_mode"] != mode]
        model = fit(train)
        y = [r["output_tokens"] for r in train]
        for size in sorted({r["model"] for r in rows if r["workload_mode"] == mode}):
            test = [r for r in rows if r["workload_mode"] == mode and r["model"] == size]
            errors = []
            for row in test:
                cls = [
                    r["output_tokens"]
                    for r in train
                    if r["workload_class"] == row["workload_class"]
                ] or y
                ema = cls[0]
                for value in cls[1:]:
                    ema = 0.8 * ema + 0.2 * value
                x = features(row)
                blind = x.copy()
                blind[2:7] = 0
                estimates = [
                    np.mean(y),
                    np.mean(cls),
                    ema,
                    np.quantile(cls, 0.9),
                    model.predict_one(x),
                    model.predict_one(blind),
                ]
                errors.append(np.abs(np.array(estimates) - row["output_tokens"]))
            yield dict(
                mode=mode,
                model=size,
                n=len(test),
                **dict(
                    zip(
                        (
                            "global_mean",
                            "class_mean",
                            "class_ema",
                            "class_q90",
                            "ridge",
                            "masked_inference",
                        ),
                        np.mean(errors, axis=0),
                        strict=True,
                    )
                ),
            )


def historical():
    return load_deduplicated_real_traces([Path(f"results/gpu_m{m}") for m in (6, 9, 10)])


def study(job):
    category, seed = job
    specs = generate_workload(
        WorkloadConfig(category=category, num_requests=40, arrival_rate_rps=3, seed=seed)
    )
    model = fit([r for r in historical() if r["workload_mode"] != category])
    policies = {
        "nested_wait": make_policy("nested_wait"),
        "v2": HeadroomAdaptiveV2Policy(),
        "no_reserve": HeadroomAdaptiveV2Policy(enable_memory_reserve=False),
        "no_budget": HeadroomAdaptiveV2Policy(enable_latency_budget=False),
        "lifo": HeadroomAdaptiveV2Policy(enable_smart_victim=False),
        "ridge": HeadroomAdaptiveV2Policy(output_predictor=model.predict_for_view),
        "elastic": ElasticReserve(),
    }
    out = []
    for name, policy in policies.items():
        result = simulate(specs, 96, policy)
        m = compute_metrics(result.records, name, category, True, result.total_time_s)
        out.append(
            dict(
                workload=category,
                seed=seed,
                variant=name,
                goodput=m.slo_goodput_rps,
                token_goodput=m.slo_goodput_tok_per_s,
                attainment=m.slo_attainment_rate,
                failures=m.num_failed,
                preemptions=m.total_preemptions,
                fairness=m.class_jain_fairness,
                starved=m.starvation_count,
                ttft95=m.ttft_p95_s,
                ttfat95=m.ttfat_p95_s,
                decision_ms_per_step=1000
                * result.total_scheduler_overhead_s
                / result.num_iterations,
            )
        )
    return out


def main():
    write(Path("experiments/prediction.csv"), list(predictions(historical())))
    with ProcessPoolExecutor(max_workers=3) as pool:
        batches = pool.map(
            study, product(["heterogeneous", "regime_shift", "memory_constrained"], range(801, 806))
        )
        write(Path("experiments/ablation.csv"), [r for batch in batches for r in batch])


if __name__ == "__main__":
    main()
