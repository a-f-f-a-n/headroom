"""Post-hoc timing checks. Never use evaluation traces to choose a controller."""

import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from benchmarks.analysis.deadlines import read
from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.reports.regression import service
from benchmarks.reports.slack_archives import combined, sources
from benchmarks.simulation.guarded_replay import ReplayCost
from benchmarks.simulation.sweep import write
from benchmarks.simulation.v4_tail import donors
from headroom.metrics.collector import is_slo_met
from headroom.schedulers import make_policy
from headroom.simulator.engine import DiscreteEventSimulator


def check(key, job, records, steps):
    # Keep actual scheduling decisions fixed when checking per-turn timing.
    samples = donors(False)
    row = dict(key=key, policy=job["policy"])
    for label, mixed in [("decode", False), ("mixed", True)]:
        turns = [
            s for s in steps if s["continuous"] and s["granted"] and bool(s["prompt"]) == mixed
        ]
        predicted = [
            mean(samples.near(s["prompt"], s["granted"], round(s["kv"], 1))) for s in turns
        ]
        row[label + "_n"] = len(turns)
        row[label + "_observed_ms"] = mean(s["gap_ms"] for s in turns)
        row[label + "_expected_ms"] = mean(predicted)
    # Let the simulator choose the grants again for the same offered sequence.
    specs = _records_to_specs(records)
    for draw in range(5):
        cfg = ReplayCost(samples, 10 * job["seed"] + draw, 1)
        cfg.batch_construction = "vllm_exact"
        sim = DiscreteEventSimulator(cfg).run(specs, make_policy(job["policy"]))
        if len(sim.records) != len(records):
            raise ValueError("Missing simulated responses")
        out = dict(row, draw=draw)
        for label, group in [("actual", records), ("replay", sim.records)]:
            out[label + "_hits"] = sum(map(is_slo_met, group))
            for metric in ("ttft", "tpot"):
                out[label + "_" + metric] = float(
                    np.percentile([1000 * getattr(r, metric + "_s") for r in group], 95)
                )
        yield out


def diagnostics(root):
    with ZipFile(root / "artifacts.zip") as z:
        for key, job, records in read(root, "slack"):
            steps, *_ = service(map(json.loads, z.open(key + "/trace.jsonl")), records)
            yield from check(key, job, records, steps)


if __name__ == "__main__":
    with combined(sources()) as root:
        write(Path("experiments/slack_diagnostics.csv"), list(diagnostics(root)))
