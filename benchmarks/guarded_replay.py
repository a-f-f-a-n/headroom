"""Closed-loop CPU sensitivity study. No GPU access and no simulated answer grading."""

import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from benchmarks.deadlines import read
from benchmarks.mixed import metrics
from benchmarks.regression import FIRST, V2
from benchmarks.regression_tables import read_csv
from benchmarks.replay_sim_fidelity import _records_to_specs
from benchmarks.sweep import write
from headroom.engine.vllm_scheduler import PaceGuard
from headroom.metrics.collector import is_slo_met, timing_checks
from headroom.schedulers.adaptive import HeadroomAdaptiveV2Policy
from headroom.schedulers.experimental import AdaptiveV3
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator

V4 = "guarded_v4"


class GuardedReplay(HeadroomAdaptiveV2Policy):
    name = V4

    def __init__(self):
        super().__init__()
        self.guard = PaceGuard()

    def build_batch(self, state):
        plan = super().build_batch(state)
        ids = plan.decode_ids
        requests = {r.request_id: r for r in (*state.running, *state.waiting, *state.preempted)}
        prompts = (
            (
                requests[k].remaining_prompt_tokens,
                1000 * (requests[k].arrival_time_s + requests[k].ttft_slo_s - state.now_s),
            )
            for k in plan.prefill_chunks
            if not requests[k].generated_tokens
        )
        budget = self.guard.limit(
            ids, state.now_s, state.max_num_batched_tokens, state.kv_occupancy, prompts
        ) - len(ids)
        for key, size in list(plan.prefill_chunks.items()):
            if budget <= 0:
                del plan.prefill_chunks[key]
            else:
                plan.prefill_chunks[key] = min(size, budget)
                budget -= plan.prefill_chunks[key]
        plan.admit_ids = [k for k in plan.admit_ids if k in plan.prefill_chunks]
        self.guard.record(dict.fromkeys(ids, 1) | plan.prefill_chunks)
        return plan


class Samples:
    """Draw from nearby observations within the same step type. Exclude idle gaps."""

    def __init__(self, steps):
        grouped = defaultdict(list)
        for r in steps:
            if not r["key"].startswith(("factor510-", "factor711-", "factor712-")):
                continue
            p, d = int(r["prompt"]), int(r["granted"])
            if not r["gap_ms"] or not (p or d):
                continue
            if not int(r["continuous"]) and not (p and not int(r["ready"])):
                continue
            grouped[bool(p), bool(d)].append((p, d, float(r["kv"]), float(r["gap_ms"])))
        self.groups = {k: np.array(v).T for k, v in grouped.items()}
        self.near = lru_cache(maxsize=8192)(self.near)

    def near(self, prompt, decode, occupancy):
        p, d, kv, dt = self.groups[bool(prompt), bool(decode)]
        distance = ((p - prompt) / 32) ** 2 + (d - decode) ** 2 + ((kv - occupancy) / 0.15) ** 2
        idx = np.argpartition(distance, min(11, len(p) - 1))[:12]
        # Keep the local residual while interpolating between measured prompt sizes.
        return np.maximum(1, dt[idx] + 0.19 * (prompt - p[idx])).tolist()


class ReplayCost(SimulatorConfig):
    def __init__(self, samples, seed, scale):
        super().__init__(
            total_kv_blocks=137, block_size_tokens=64, max_num_seqs=32, max_num_batched_tokens=2048
        )
        self.samples, self.rng, self.scale = samples, random.Random(seed), scale

    def estimate_step_time_s(self, num_prefill_tokens, num_decode_tokens, total_kv_tokens_in_batch):
        p, d = num_prefill_tokens, num_decode_tokens
        if not (p or d):
            return 0
        fill = (total_kv_tokens_in_batch + p + d) / (self.total_kv_blocks * self.block_size_tokens)
        neighbors = self.samples.near(p, d, round(fill, 1))
        return self.scale * self.rng.choice(neighbors) / 1000


def score(rows):
    return dict(
        hits=sum(map(is_slo_met, rows)),
        short=sum(is_slo_met(r) for r in rows if r.workload_class == "interactive"),
        docs=sum(is_slo_met(r) for r in rows if r.workload_class == "long_context"),
    )


def class_misses(rows):
    return {
        f"{name}_{metric}_miss": sum(
            r.workload_class == cls
            and timing_checks(r).get(metric) is False
            for r in rows
        )
        for name, cls in [("short", "interactive"), ("doc", "long_context")]
        for metric in ("ttft", "tpot")
    }


def run():
    samples = Samples(read_csv("steps.csv"))
    for archive, prefix in [("regression", "factor"), ("boundary", "eval")]:
        for _key, job, rows in read(Path("results/gpu_" + archive), prefix):
            if job["policy"] != V2:
                continue
            seed = job["seed"]
            specs = _records_to_specs(rows)
            for scale in (1.0, 0.9, 1.1):
                for rep in range(3):
                    for policy, factory in [
                        (V2, HeadroomAdaptiveV2Policy),
                        (FIRST, AdaptiveV3),
                        (V4, GuardedReplay),
                    ]:
                        cost = ReplayCost(samples, 10 * seed + rep, scale)
                        result = DiscreteEventSimulator(cost).run(specs, factory())
                        if len(result.records) != 96:
                            raise ValueError("Incomplete replay")
                        stats = metrics(result.records, result.total_time_s)
                        scores = score(result.records)
                        if scores["hits"] != scores["short"] + scores["docs"]:
                            raise ValueError("Unexpected class")
                        yield dict(
                            archive=archive,
                            seed=seed,
                            rep=rep,
                            scale=scale,
                            policy=policy,
                            **{f"measured_v2_{k}": v for k, v in score(rows).items()},
                            **scores,
                            **class_misses(result.records),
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
    write(Path("experiments/guarded_replay.csv"), list(run()))
