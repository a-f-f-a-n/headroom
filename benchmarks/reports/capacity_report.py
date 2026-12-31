"""Matched comparisons from verified T4 load windows and transfer probes."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

import numpy as np

from benchmarks.campaign import plan, verify_campaign
from benchmarks.quality.client_scores import scores
from benchmarks.reports.ladder_report import label
from benchmarks.reports.slack_report import LATENCY, paired
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import is_slo_met, timing_checks
from headroom.types import RequestRecord
from headroom.workloads.capacity import RATES, SUSTAINED_RATES, WINDOW_SECONDS
from scripts.pilot_report import decoded_boundary

BASE = "fcfs_async"
TABLE = "guarded_v4_table"
ASYNC = TABLE + "_async"
POLICIES = (BASE, TABLE, ASYNC)


def verified(roots, partial=False, campaign="capacity"):
    expected = plan(campaign)
    seen = set()
    commit = None
    for root in roots:
        ledger = json.loads((root / "usage.json").read_text())
        commit = commit or ledger["commit"]
        path = root / "artifacts.zip"
        if (
            commit != ledger["commit"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != ledger["sha256"]
        ):
            raise ValueError("Snapshot or digest mismatch")
        jobs = {k: expected[k] for k in ledger["finished"] if k not in ledger.get("errors", [])}
        if seen.intersection(jobs) or any(ledger["jobs"][k] != j for k, j in jobs.items()):
            raise ValueError("Duplicate or changed trial")
        if not partial:
            for k in jobs:
                if not all(x in jobs for x in expected if x.split("-")[0] == k.split("-")[0]):
                    raise ValueError("Incomplete within-assignment match")
        verify_campaign(path, jobs, commit)
        with ZipFile(path) as z:
            for key, job in jobs.items():
                seen.add(key)
                yield z, key, job
    if not partial and seen != set(expected):
        raise ValueError(f"Missing cases {set(expected) - seen}")


def describe(records, rate, previous_end, fixed):
    rows = sorted(records, key=lambda r: r.arrival_time_s)
    t0 = rows[0].arrival_time_s
    end = max(r.completion_time_s for r in rows)
    seconds = end - t0
    hits = sum(
        r.status == "completed" and all(timing_checks(r).values()) if fixed else is_slo_met(r)
        for r in rows
    )
    result = dict(
        rate=rate,
        n=len(rows),
        hits=hits,
        attainment=100 * hits / len(rows),
        seconds=seconds,
        goodput=hits / seconds,
        tokens_s=sum(r.output_tokens for r in rows) / seconds,
        failed=sum(r.status != "completed" for r in rows),
        length_stops=sum(r.metadata["finish_reason"] == "length" for r in rows),
        forced=fixed,
        spill=previous_end > t0,
    )
    for name, attr in LATENCY.items():
        values = [getattr(r, attr) * 1000 for r in rows if getattr(r, attr) is not None]
        result[name] = float(np.percentile(values, 95)) if values else None
        result[name + "_missing"] = len(rows) - len(values)
        result[name + "_misses"] = sum(timing_checks(r).get(name) is False for r in rows)
    half = len(rows) // 2
    result["growth"] = 1000 * (
        median(r.ttft_s for r in rows[half:]) - median(r.ttft_s for r in rows[:half])
    )
    return result, end


def evaluate(roots, local=None, partial=False, campaign="capacity"):
    from transformers import AutoTokenizer

    tokenizers = {}
    rows = []
    outputs = defaultdict(dict)
    for z, key, job in verified(roots, partial, campaign):
        m = json.loads(z.read(key + "/manifest.json"))
        records = [RequestRecord(**json.loads(line)) for line in z.open(key + "/records.jsonl")]
        model = m["config"]["model"]
        fixed = job.get("fixed", False)
        if model not in tokenizers:
            tokenizers[model] = AutoTokenizer.from_pretrained(
                local / model.split("-")[-1] if local else model, revision=m["revision"]
            )
        tok = tokenizers[model]
        if any(decoded_boundary(r, tok) != r.first_answer_token_time_s for r in records):
            raise ValueError("Invalid answer boundary")
        group = defaultdict(list)
        for r in records:
            rate = (
                int(r.metadata["regime_phase"])
                if job["workload"] in ("capacity", "a100", "sustained")
                else job["rate"]
            )
            group[rate].append(r)
        if job["workload"] == "sustained" and {
            r: len(rows_at_rate) for r, rows_at_rate in group.items()
        } != {r: r * WINDOW_SECONDS for r in SUSTAINED_RATES}:
            raise ValueError("Invalid sustained windows")
        variant = job.get("phase_variant") or ("device_profile" if job.get("calibrate") else label(job))
        previous = 0
        for rate, rs in sorted(group.items()):
            if job["workload"] in ("capacity", "a100") and len(rs) != 48:
                raise ValueError("Invalid load phase")
            stats, previous = describe(rs, rate, previous, fixed)
            inputs = {r.request_id: r.metadata["output_ids"] for r in rs}
            outputs[job["seed"], rate][variant] = inputs
            grading = scores(rs, m, tok)["all"] if not fixed else {}
            rows.append(
                dict(
                    key=key,
                    policy=variant,
                    seed=job["seed"],
                    model=model.split("-")[-1],
                    workload=job["workload"],
                    **stats,
                    raw=grading.get("raw"),
                    parsed=grading.get("parsed"),
                    timely_correct=grading.get("timely"),
                    preemptions=sum(r.num_preemptions for r in rs)
                    if m["config"]["scheduler_cls"]
                    else None,
                )
            )
    changes = []
    for (seed, rate), variants in outputs.items():
        for a, b in combinations(sorted(variants), 2):
            if variants[a].keys() != variants[b].keys():
                raise ValueError("Request mismatch")
            changes.append(
                dict(
                    seed=seed,
                    rate=rate,
                    a=a,
                    b=b,
                    n=len(variants[a]),
                    changed=sum(ids != variants[b][k] for k, ids in variants[a].items()),
                )
            )
    return rows, changes


def passes(group):
    return sum(r["hits"] for r in group) >= 0.99 * sum(r["n"] for r in group) and all(
        r["ttft"] < 300
        and r["growth"] <= 300
        and not r["spill"]
        and not r["failed"]
        and not r["length_stops"]
        and not r["ttft_missing"]
        for r in group
    )


def summarize(rows, *, workload="capacity", rates=RATES, seeds=(1601, 1602, 1603), policies=POLICIES):
    capacity = {}
    series = []
    contrasts = {}
    for policy in policies:
        highest = 0
        contiguous = True
        for rate in rates:
            group = sorted(
                [
                    r
                    for r in rows
                    if r["policy"] == policy and r["workload"] == workload and r["rate"] == rate
                ],
                key=lambda r: r["seed"],
            )
            if [r["seed"] for r in group] != list(seeds):
                raise ValueError("Require all three seeds")
            passed = passes(group)
            contiguous = contiguous and passed
            if contiguous:
                highest = rate
            series.append(
                dict(
                    policy=policy,
                    rate=rate,
                    passed=passed,
                    hits=sum(r["hits"] for r in group),
                    n=sum(r["n"] for r in group),
                    worst_ttft=max(r["ttft"] for r in group),
                    **{
                        m: mean(r[m] for r in group)
                        for m in [*LATENCY, "goodput", "attainment", "tokens_s"]
                    },
                )
            )
        capacity[policy] = highest
    for rate in rates:
        index = {
            (r["seed"], r["policy"]): r
            for r in rows
            if r["workload"] == workload and r["rate"] == rate
        }
        contrasts[rate] = {
            f"{b} minus {a}": {
                m: paired([index[i, b][m] - index[i, a][m] for i in seeds])
                for m in ("goodput", "attainment", *LATENCY)
            }
            for a, b in combinations(policies, 2)
        }
    return dict(capacity=capacity, series=series, contrasts=contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--local", type=Path)
    p.add_argument("--sustained", action="store_true")
    args = p.parse_args()
    if args.sustained:
        data, diffs = evaluate(args.roots, args.local, campaign="sustained")
        for row in data:
            row["passed"] = passes([row])
        write(Path("experiments/sustained.csv"), data)
        write(Path("experiments/sustained_sequences.csv"), diffs)
        raise SystemExit(0)
    data, diffs = evaluate(args.roots, args.local)
    summary = summarize(data)
    write(Path("experiments/capacity.csv"), data)
    write(Path("experiments/capacity_sequences.csv"), diffs)
    write(Path("experiments/capacity_summary.csv"), summary["series"])
    Path("experiments/capacity.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
