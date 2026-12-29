"""Matched legacy and vLLM running-order replays with independent T4 timing donors."""

from pathlib import Path
from statistics import mean

from benchmarks.analysis.deadlines import read
from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.reports.regression import V3
from benchmarks.simulation.guarded_replay import V2, ReplayCost, score
from benchmarks.simulation.sweep import write
from benchmarks.simulation.v4_tail import donors
from headroom.schedulers import make_policy
from headroom.schedulers.experimental import AdaptiveV3
from headroom.simulator.engine import DiscreteEventSimulator


def factory(name):
    if name in (V3, "paced_only", "paced_decode_first", "elastic_reserve"):
        p = AdaptiveV3(elastic=name != "paced_only", protect_decode=name != "elastic_reserve")
        p.name = name
        return p
    return make_policy(name)


def audit():
    for source, groups in [("paced", "parcel"), ("regression", ("factor", "limit"))]:
        for key, j, rows in read(Path("results/gpu_" + source), groups):
            specs = _records_to_specs(rows)
            observed = score(rows)["hits"]
            elapsed = max(r.completion_time_s for r in rows) - min(r.arrival_time_s for r in rows)
            for mode in ["legacy", "vllm_exact"]:
                for draw in range(5):
                    cfg = ReplayCost(donors(False), 10 * j["seed"] + draw, 1)
                    cfg.max_num_seqs = j.get("seqs", 32)
                    cfg.batch_construction = mode
                    result = DiscreteEventSimulator(cfg).run(specs, factory(j["policy"]))
                    hits = score(result.records)["hits"]
                    yield dict(
                        key=key,
                        seed=j["seed"],
                        policy=j["policy"],
                        mode=mode,
                        draw=draw,
                        observed=observed,
                        predicted=hits,
                        error=abs(hits - observed),
                        observed_rps=observed / elapsed,
                        predicted_rps=hits / result.total_time_s,
                        skips=result.skipped_decodes,
                    )


if __name__ == "__main__":
    rows = list(audit())
    write(Path("experiments/native_replay.csv"), rows)
    for mode in ["legacy", "vllm_exact"]:
        for prefix in ["parcel", "factor", "limit"]:
            group = [
                r
                for r in rows
                if r["mode"] == mode and r["key"].startswith(prefix) and r["policy"] in (V2, V3)
            ]
            print(
                mode,
                prefix,
                mean(x["error"] for x in group),
                mean(abs(x["observed_rps"] - x["predicted_rps"]) for x in group),
            )
            for name in (V2, V3):
                sub = [r for r in group if r["policy"] == name]
                if sub:
                    print(name, mean(x["observed"] for x in sub), mean(x["predicted"] for x in sub))
