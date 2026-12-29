"""Counterfactual first-token experiments only. No changes to deployed v4."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from benchmarks.analysis.deadlines import read
from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.reports.regression_tables import read_csv
from benchmarks.simulation.guarded_replay import V2, V4, ReplayCost, Samples, score
from benchmarks.simulation.sweep import write
from headroom.engine.vllm_scheduler import PaceGuard
from headroom.schedulers import make_policy
from headroom.schedulers.guarded import GuardedV4
from headroom.simulator.engine import DiscreteEventSimulator

ROOT = Path("results/gpu_guarded")
FIT = range(801, 805)


def profile(root, prefix="guard", seeds=FIT):
    steps = []
    with ZipFile(root / "artifacts.zip") as z:
        for key, job, _ in read(root, prefix):
            if job["seed"] not in seeds:
                continue
            rows = [
                r for r in map(json.loads, z.open(key + "/trace.jsonl")) if r["event"] == "step"
            ]
            first = True
            for r, nxt in zip(rows, rows[1:], strict=False):
                ids = r["allocations"]
                if not ids or any(k.startswith("warmup") for k in ids):
                    continue
                if first:
                    first = False
                    continue
                if not ids.keys() & nxt["allocations"].keys():
                    continue
                d = sum(k in ids for k in r["ready_decodes"])
                p = sum(v for k, v in ids.items() if k not in r["ready_decodes"])
                steps.append(
                    dict(
                        key=key,
                        prompt=p,
                        granted=d,
                        kv=r["kv_usage"],
                        gap_ms=1000 * (nxt["monotonic_s"] - r["monotonic_s"]),
                        continuous=1,
                    )
                )
    return steps


class Empirical(Samples):
    def __init__(self, steps):
        self.groups = {}
        for mixed in ((False, True), (True, False), (True, True)):
            self.groups[mixed] = np.array(
                [
                    (r["prompt"], r["granted"], r["kv"], r["gap_ms"])
                    for r in steps
                    if (bool(r["prompt"]), bool(r["granted"])) == mixed
                ]
            ).T
        self.near = lru_cache(maxsize=16384)(self.near)


class Probe(PaceGuard):
    def __init__(self, kind, cap):
        super().__init__()
        self.kind, self.cap = kind, cap

    def limit(self, ready, now_s, ceiling, kv_usage, prompts=(), targets_ms=None):
        prompts = list(prompts)
        base = super().limit(ready, now_s, ceiling, kv_usage, prompts, targets_ms)
        if not ready or not prompts or self.kind == "early":
            return base
        if self.kind == "fixed":
            return min(ceiling, self.cap + len(ready))
        credit = min(n * targets_ms[k] - 1000 * (now_s - t) for k, (t, n) in self._streams.items())
        if self.kind == "fit":
            # Avoid paying a second large step for a short residual.
            left = prompts[0][0]
            if left <= 96:
                return min(ceiling, len(ready) + left)
            if credit < -8:
                return len(ready)
            if 288 < left < 520:
                return min(ceiling, len(ready) + 256)
            if left > self.cap + 288:
                return min(ceiling, len(ready) + max(self.cap, min(768, left - 280)))
        if credit < -10:
            return len(ready)
        return min(ceiling, self.cap + len(ready))


class TrialPolicy(GuardedV4):
    def __init__(self, kind, cap):
        super().__init__()
        self.guard = Probe(kind, cap)

    def order_waiting(self, candidates, state):
        ordered = super().order_waiting(candidates, state)
        if self.guard.kind != "short":
            return ordered
        # Age takes precedence once a queued prompt has waited 100 ms.
        return sorted(
            ordered,
            key=lambda r: (
                (0, r.arrival_time_s)
                if state.now_s - r.arrival_time_s >= 0.1
                else (1, int(r.remaining_prompt_tokens > 96))
            ),
        )

    def build_batch(self, state):
        if self.guard.kind == "early":
            # Override the local scheduling objective, never the scorer.
            def urgent(prompts):
                return [replace(r, ttft_slo_s=min(0.3, r.ttft_slo_s)) for r in prompts]

            state = replace(
                state,
                waiting=urgent(state.waiting),
                running=urgent(state.running),
                preempted=urgent(state.preempted),
            )
        return super().build_batch(state)


class StressCost(ReplayCost):
    def __init__(self, model, seed, condition):
        super().__init__(model, seed, 1.1 if condition == "slow" else 1)
        self.shock = condition == "startup"

    def estimate_step_time_s(self, num_prefill_tokens, num_decode_tokens, total_kv_tokens_in_batch):
        if self.shock and (num_prefill_tokens or num_decode_tokens):
            self.shock = False
            return 1.300
        return super().estimate_step_time_s(
            num_prefill_tokens, num_decode_tokens, total_kv_tokens_in_batch
        )


def measure(rows):
    if any(r.ttft_s is None or r.status != "completed" for r in rows):
        raise ValueError("Incomplete request in latency study")
    delay = np.array([1000 * r.ttft_s for r in rows])
    gaps = [
        1000 * (b - a)
        for r in rows
        for a, b in zip(r.token_timestamps_s, r.token_timestamps_s[1:], strict=False)
    ]
    return dict(
        short_n=sum(r.workload_class == "interactive" for r in rows),
        tpot_miss=sum(r.tpot_s > r.tpot_slo_s for r in rows if r.tpot_s is not None),
        **score(rows),
        n=len(rows),
        p95=np.percentile(delay, 95),
        above=sum(delay >= 300),
        max_gap=max(gaps),
        failed=sum(r.status != "completed" for r in rows),
        preemptions=sum(r.num_preemptions for r in rows),
    )


@lru_cache
def donors(old):
    return Samples(read_csv("steps.csv")) if old else Empirical(profile(ROOT))


@lru_cache
def cases():
    return {j["seed"]: rows for _, j, rows in read(ROOT, "guard") if j["policy"] == V2}


def simulate(job):
    seed, rep, condition, (kind, cap) = job
    policy = make_policy(kind) if kind in (V2, V4) else TrialPolicy(kind, cap)
    cost = StressCost(donors(condition == "legacy"), 10 * seed + rep, condition)
    sim = DiscreteEventSimulator(cost).run(_records_to_specs(cases()[seed]), policy)
    if len(sim.records) != 96:
        raise ValueError("Incomplete trial")
    delays = [1000 * r.ttft_s for r in sim.records]
    return dict(
        seed=seed, rep=rep, condition=condition, kind=kind, cap=cap, **measure(sim.records)
    ), delays


def aggregate(rows):
    groups = {}
    for row, delays in rows:
        groups.setdefault((row["condition"], row["kind"], row["cap"]), []).append((row, delays))
    for (condition, kind, cap), group in groups.items():
        items = [row for row, _ in group]
        total = sum(x["n"] for x in items)
        hits = sum(x["hits"] for x in items)
        p95 = mean(x["p95"] for x in items)
        yield dict(
            condition=condition,
            kind=kind,
            cap=cap,
            runs=len(group),
            hits=hits,
            total=total,
            attainment=hits / total,
            mean_p95=p95,
            pooled_p95=np.percentile(np.concatenate([d for _, d in group]), 95),
            worst_p95=max(x["p95"] for x in items),
            max_gap=max(x["max_gap"] for x in items),
            joint_runs=sum(x["p95"] < 300 and x["hits"] >= 0.99 * x["n"] for x in items),
            passes=int(p95 < 300 and hits >= 0.99 * total),
        )


if __name__ == "__main__":
    controls = [(V2, 0), (V4, 0), ("early", 0)]
    grid = [
        (k, c)
        for k in ("fixed", "credit", "fit")
        for c in (256, 512, 560, 608, 640, 704, 768, 896, 1024)
    ]
    choices = controls + [(k, 640) for k in ("fixed", "credit", "fit", "short")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        dev = list(
            pool.map(simulate, product(FIT, range(5), ["nominal"], controls + grid), chunksize=8)
        )
        write(Path("experiments/v4_tail_screen.csv"), list(aggregate(dev)))
        check = list(
            pool.map(
                simulate,
                product(
                    range(805, 809), range(5), ["nominal", "slow", "startup", "legacy"], choices
                ),
                chunksize=8,
            )
        )
    write(Path("experiments/v4_tail_runs.csv"), [r for r, _ in check])
    write(Path("experiments/v4_tail_summary.csv"), list(aggregate(check)))
