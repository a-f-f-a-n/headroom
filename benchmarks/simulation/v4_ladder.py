"""Paired CPU interventions using a separate T4 assignment as the step-time donor."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.reports.slack_archives import combined, sources
from benchmarks.simulation.guarded_replay import ReplayCost
from benchmarks.simulation.sweep import write
from benchmarks.simulation.v4_tail import Empirical, cases, profile
from headroom.engine.vllm_scheduler import CALIBRATED
from headroom.metrics.collector import is_slo_met, timing_checks
from headroom.schedulers import make_policy
from headroom.simulator.engine import DiscreteEventSimulator

POLICIES = ["fcfs", "headroom_adaptive_v2", "guarded_v4", "guarded_v4_slack", *CALIBRATED]
SETTINGS = [(4, 137), (6, 137), (6, 80)]


@lru_cache
def timing():
    with combined(sources()) as root:
        return Empirical(profile(root, "slack", range(1205, 1209)))


def sweep(job, policies=POLICIES, factory=make_policy):
    seed, (rate, blocks) = job
    rng = Random(seed)
    sample = rng.sample([r for group in cases().values() for r in group], 96)
    specs = [
        replace(r, request_id=f"{r.request_id}-{i}", arrival_time_s=(i + rng.random() / 2) / rate)
        for i, r in enumerate(_records_to_specs(sample))
    ]
    trials = []
    for name in policies:
        cfg = ReplayCost(timing(), seed, 1)
        cfg.batch_construction = "vllm_exact"
        cfg.total_kv_blocks = blocks
        result = DiscreteEventSimulator(cfg).run(specs, factory(name))
        rows = result.records
        if len(rows) != 96 or {r.request_id for r in rows} != {r.request_id for r in specs}:
            raise ValueError("Incomplete trial")
        hits = sum(map(is_slo_met, rows))
        trials.append(
            dict(
                seed=seed,
                rate=rate,
                blocks=blocks,
                policy=name,
                hits=hits,
                failed=sum(r.status != "completed" for r in rows),
                preemptions=sum(r.num_preemptions for r in rows),
                skips=result.skipped_decodes,
                goodput=hits / result.total_time_s,
                **{
                    m + "_misses": sum(timing_checks(r).get(m) is False for r in rows)
                    for m in ("ttft", "tpot")
                },
                **{
                    m: float(
                        np.percentile(
                            [
                                1000 * getattr(r, m + "_s")
                                for r in rows
                                if getattr(r, m + "_s") is not None
                            ],
                            95,
                        )
                    )
                    for m in ("ttft", "tpot")
                },
            )
        )
    return trials


def summary(rows):
    for rate, blocks in SETTINGS:
        for policy in POLICIES:
            group = [
                r for r in rows if (r["rate"], r["blocks"], r["policy"]) == (rate, blocks, policy)
            ]
            yield dict(
                rate=rate,
                blocks=blocks,
                policy=policy,
                **{
                    m: sum(r[m] for r in group)
                    for m in (
                        "hits",
                        "failed",
                        "preemptions",
                        "skips",
                        "ttft_misses",
                        "tpot_misses",
                    )
                },
                **{m: mean(r[m] for r in group) for m in ("goodput", "ttft", "tpot")},
            )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = [
            r for batch in pool.map(sweep, product(range(1301, 1313), SETTINGS)) for r in batch
        ]
    write(Path("experiments/v4_ladder.csv"), results)
    write(Path("experiments/v4_ladder_summary.csv"), list(summary(results)))
