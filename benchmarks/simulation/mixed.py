"""Paired synthetic class experiments. See docs/mixed_protocol.md."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.simulation.sweep import simulate, write
from headroom.metrics.collector import is_slo_met, jain_fairness_index, timing_checks
from headroom.schedulers import make_policy
from headroom.schedulers.experimental import AdaptiveV3
from headroom.types import WorkloadClass
from headroom.workloads.generator import WorkloadConfig, _build_single_request

CLASSES = (WorkloadClass.INTERACTIVE, WorkloadClass.LONG_CONTEXT, WorkloadClass.REASONING)
MIXES = ("balanced", *map(str, CLASSES), "dynamic")
V2 = "headroom_adaptive_v2"
BASE = ("fcfs", "nested_wait", "pascal_phase", "cascade_budget", V2, "no_phase")


def workload(seed, mix, rate):
    if mix not in MIXES or rate <= 0:
        raise ValueError("Invalid mix or rate")
    streams = np.random.SeedSequence(seed).spawn(5)
    gaps, order, *lengths = map(np.random.default_rng, streams)
    times = np.r_[0, gaps.exponential(size=29).cumsum()] / rate
    if mix == "dynamic":
        ids = np.concatenate([order.permutation([i] * 7 + [0, 1, 2]) for i in range(3)])
    else:
        ids = order.permutation(
            [0, 1, 2] * 10 if mix == "balanced" else [CLASSES.index(mix)] * 21 + [0, 1, 2] * 3
        )
    cfg = WorkloadConfig(category=mix, num_requests=30, seed=seed, arrival_rate_rps=rate)
    return [
        _build_single_request(lengths[i], k, float(times[k]), CLASSES[i], cfg)
        for k, i in enumerate(ids)
    ]


def metrics(rows, elapsed):
    def tail(field):
        vals = [v for r in rows if (v := getattr(r, field)) is not None]
        return float(np.percentile(vals, 95)) if vals else None

    hits = sum(map(is_slo_met, rows))
    return dict(
        n=len(rows),
        hits=hits,
        attainment=hits / len(rows),
        goodput=hits / elapsed,
        failed=sum(r.status != "completed" for r in rows),
        ttft95=tail("ttft_s"),
        ttfat95=tail("ttfat_s"),
        wait95=tail("queue_wait_s"),
        wait10=sum(r.queue_wait_s is not None and r.queue_wait_s >= 10 for r in rows),
        preemptions=sum(r.num_preemptions for r in rows),
        recomputed=sum(r.recomputed_tokens for r in rows),
        **{
            f"miss_{k}": sum(timing_checks(r).get(k) is False for r in rows)
            for k in ("ttft", "ttfat", "tpot", "e2e")
        },
    )


FOLLOW = ("fcfs", V2, "no_reasoning", "decode_cap", "elastic", "adaptive_v3")


def policy_for(name):
    if name == "no_phase":
        return make_policy(V2, enable_phase_awareness=False)
    if name == "no_reasoning":
        return make_policy(V2, enable_reasoning_protection=False)
    if name in ("decode_cap", "elastic", "adaptive_v3"):
        return AdaptiveV3(elastic=name != "decode_cap", protect_decode=name != "elastic")
    return make_policy(name)


def run(job):
    seed, mix, rate, blocks, name = job
    policy = policy_for(name)
    specs = workload(seed, mix, rate)
    result = simulate(specs, blocks, policy)
    key = dict(seed=seed, mix=mix, rate=rate, blocks=blocks, policy=name)
    rows = result.records
    groups = [
        dict(
            **key,
            group=str(cls),
            **metrics([r for r in rows if r.workload_class == cls], result.total_time_s),
        )
        for cls in CLASSES
    ]
    rates = [r["attainment"] for r in groups]
    return [
        dict(
            **key,
            group="all",
            **metrics(rows, result.total_time_s),
            worst=min(rates),
            jain=jain_fairness_index(rates) if any(rates) else None,
            peak_kv=result.peak_kv_occupancy,
        ),
        *groups,
    ]


def campaign(path, seeds, policies):
    jobs = product(seeds, MIXES, (1, 4), (64, 192), policies)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(run, jobs) for row in batch]
    write(Path(path), rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    if parser.parse_args().follow:
        campaign("experiments/mixed_follow.csv", range(401, 406), FOLLOW)
    else:
        campaign("experiments/mixed.csv", range(301, 306), BASE)
