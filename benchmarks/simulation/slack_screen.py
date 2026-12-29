"""Frozen two-stage CPU frontier. Check only the development winner."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.simulation.sweep import write
from benchmarks.simulation.v4_tail import V4, ReplayCost, cases, donors
from headroom.engine.vllm_scheduler import SlackGuard
from headroom.metrics.collector import is_slo_met
from headroom.schedulers import make_policy
from headroom.simulator.engine import DiscreteEventSimulator


def run(job):
    seed, (cap, debt) = job
    rng = Random(seed)
    rows = rng.sample([r for group in cases().values() for r in group], 96)
    specs = [
        replace(r, request_id=f"{r.request_id}-{i}", arrival_time_s=(i + rng.random() / 2) / 6)
        for i, r in enumerate(_records_to_specs(rows))
    ]
    cfg = ReplayCost(donors(False), seed, 1)
    cfg.batch_construction = "vllm_exact"
    policy = make_policy(V4)
    if cap:
        policy.guard = SlackGuard(cap, debt)
    result = DiscreteEventSimulator(cfg).run(specs, policy)
    records = result.records
    if len(records) != 96:
        raise ValueError("Missing arrivals")
    hits = sum(map(is_slo_met, records))
    return dict(
        seed=seed,
        cap=cap,
        debt=debt,
        hits=hits,
        failed=sum(r.status != "completed" for r in records),
        ttft=float(1000 * np.percentile([r.ttft_s for r in records], 95)),
        tpot=float(1000 * np.percentile([r.tpot_s for r in records], 95)),
        goodput=hits / result.total_time_s,
        skips=result.skipped_decodes,
    )


def summarize(rows):
    base = {r["seed"]: r for r in rows if not r["cap"]}
    for cap, debt in sorted({(r["cap"], r["debt"]) for r in rows}):
        group = [r for r in rows if (r["cap"], r["debt"]) == (cap, debt)]
        if sorted(r["seed"] for r in group) != sorted(base):
            raise ValueError("Incomplete pairs")
        yield dict(
            cap=cap,
            debt=debt,
            wins=sum(r["ttft"] < base[r["seed"]]["ttft"] for r in group),
            attainment=sum(r["hits"] for r in group) / (96 * len(group)),
            failed=sum(r["failed"] for r in group),
            **{m: mean(r[m] for r in group) for m in ("ttft", "tpot", "goodput")},
        )


def dominates(a, b):
    return (
        a["ttft"] <= b["ttft"]
        and a["tpot"] <= b["tpot"]
        and a["goodput"] >= b["goodput"]
        and any(a[m] != b[m] for m in ["ttft", "tpot", "goodput"])
    )


def passes(r, b, n):
    return bool(
        r["cap"]
        and r["ttft"] <= 0.8 * b["ttft"]
        and r["wins"] >= n
        and r["attainment"] >= 0.99
        and r["goodput"] >= 0.99 * b["goodput"]
        and r["tpot"] <= b["tpot"] + 5
        and not r["failed"]
        and not dominates(b, r)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    path = Path("experiments/slack_selection.json")
    if check:
        selection = json.loads(path.read_text())
        choices = [(selection["cap"], selection["debt"])]
        seeds = range(1101, 1113)
    else:
        choices = list(product([256, 512, 560, 608, 640, 704, 768], [0, 10, 25]))
        seeds = range(1001, 1009)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, product(seeds, [(0, 0), *choices]), chunksize=6))
    summary = list(summarize(rows))
    for row in summary:
        row["frontier"] = not any(dominates(other, row) for other in summary)
        row["eligible"] = row["frontier"] and passes(row, summary[0], 10 if check else 7)
    suffix = "check" if check else "development"
    write(Path(f"experiments/slack_{suffix}.csv"), rows)
    write(Path(f"experiments/slack_{suffix}_summary.csv"), summary)
    if not check:
        eligible = [r for r in summary if r["eligible"]]
        if not eligible:
            raise SystemExit("No eligible development point")
        path.write_text(json.dumps(min(eligible, key=lambda r: r["ttft"]), indent=2) + "\n")
