"""Paired T4 statistics. Enumerate all seed-level resamples without Monte Carlo."""

import argparse
import json
from functools import lru_cache
from itertools import combinations, product
from math import factorial, prod
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from benchmarks.campaign import plan
from benchmarks.quality.client_scores import scores
from benchmarks.reports.regression import service, trace_summary
from benchmarks.reports.slack_archives import combined, sources
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import is_slo_met, timing_checks
from headroom.types import RequestRecord
from scripts.campaign_report import report

LATENCY = dict(ttft="ttft_s", ttfat="ttfat_s", tpot="tpot_s", e2e="e2e_latency_s")
POLICIES = ["headroom_adaptive_v2", "guarded_v4", "guarded_v4_slack"]
METRICS = [
    "goodput",
    "attainment",
    "parsed_goodput",
    *LATENCY,
    "preemptions",
    "failed",
    "truncated",
    "raw",
    "parsed",
    "timely",
]


@lru_cache
def resamples(n):
    # Stars and bars. Weight each seed-count vector by its permutations.
    counts = []
    weights = []
    for bars in combinations(range(2 * n - 1), n - 1):
        c = np.diff((-1, *bars, 2 * n - 1)) - 1
        counts.append(c)
        weights.append(factorial(n) // prod(map(factorial, c)))
    assert sum(weights) == n**n
    return np.array(counts), np.array(weights), np.array(list(product([-1, 1], repeat=n)))


def paired(deltas):
    n = len(deltas)
    if not 1 <= n <= 8 or not np.isfinite(deltas).all():
        raise ValueError("Expected 1–8 finite paired contrasts")
    counts, weights, signs = resamples(n)
    means = counts @ deltas / n
    order = means.argsort()
    cdf = weights[order].cumsum()
    bounds = means[order[np.searchsorted(cdf, np.array([0.025, 0.975]) * n**n)]]
    effect = float(np.mean(deltas))
    p = np.mean(np.abs(signs @ deltas / n) >= abs(effect) - 1e-12)
    return dict(mean=effect, ci95=bounds.tolist(), sign_flip_p=float(p), deltas=deltas)


def summarize(rows, changes, pooled):
    groups = {
        p: sorted([r for r in rows if r["policy"] == p], key=lambda r: r["seed"]) for p in POLICIES
    }
    stats = {}
    for p, g in groups.items():
        if [r["seed"] for r in g] != list(range(1201, 1209)):
            raise ValueError("Unpaired seeds")
        stats[p] = dict(
            total={
                m: sum(r[m] for r in g)
                for m in [
                    "n",
                    "slo_passes",
                    "failed",
                    "truncated",
                    "preemptions",
                    "missed",
                    "incomplete",
                    "raw",
                    "accepted",
                    "parsed",
                    "timely",
                ]
            },
            means={m: mean(r[m] for r in g) for m in METRICS},
            worst={m: max(r[m] for r in g) for m in LATENCY},
            pooled={m: float(np.percentile(pooled[p][m], 95)) for m in LATENCY},
            joint_runs=sum(r["ttft"] < 300 and r["attainment"] >= 99 for r in g),
        )
    contrasts = {}
    for a, b in combinations(POLICIES, 2):
        pairs = list(zip(groups[a], groups[b], strict=True))
        changed = [changes[frozenset([x["key"], y["key"]])] for x, y in pairs]
        contrasts[b + " minus " + a] = dict(
            changed_by_seed=changed,
            changed=sum(changed),
            **{m: paired([y[m] - x[m] for x, y in pairs]) for m in METRICS},
        )
    return dict(policies=stats, contrasts=contrasts)


def evaluate(root, local, partial=False):
    from transformers import AutoTokenizer

    ledger = json.loads((root / "usage.json").read_text())
    if ledger["jobs"] != plan("slack") or (not partial and ledger["stage"] != "complete"):
        raise ValueError("Unexpected campaign")
    data = report(root, local, partial)
    rows = []
    pooled = {p: {m: [] for m in LATENCY} for p in POLICIES}
    revisions = json.loads(Path("configs/qwen3_revisions.json").read_text())
    tok = None
    with ZipFile(root / "artifacts.zip") as z:
        for key, run in data["runs"].items():
            m = json.loads(z.read(key + "/manifest.json"))
            if "T4" not in run["gpu_type"] or run["n"] != 96:
                raise ValueError("Unexpected device or sample size")
            packages = {r["name"]: r["version"] for r in json.loads(m["packages"])}
            if (
                packages.get("vllm") != "0.35.0"
                or packages.get("transformers") != "5.25.1"
                or m["revision"] != revisions[run["model"]]
            ):
                raise ValueError("Unexpected runtime or model revision")
            if tok is None:
                tok = AutoTokenizer.from_pretrained(
                    local / "0.6B" if local else run["model"], revision=m["revision"]
                )
            records = [RequestRecord(**json.loads(line)) for line in z.open(key + "/records.jsonl")]
            steps, *_ = service(map(json.loads, z.open(key + "/trace.jsonl")), records)
            stats = scores(records, m, tok)
            assert stats["all"]["raw"] == run["correct"]
            row = dict(
                key=key,
                **{
                    k: run[k]
                    for k in [
                        "policy",
                        "seed",
                        "n",
                        "seconds",
                        "slo_passes",
                        "goodput",
                        "preemptions",
                        "failed",
                        "truncated",
                        "output_tokens",
                    ]
                },
                **stats["all"],
                attainment=100 * run["slo_passes"] / run["n"],
                parsed_goodput=stats["all"]["timely"] / run["seconds"],
                **trace_summary(steps),
            )
            for category in ("interactive", "long_context"):
                group = [r for r in records if r.workload_class == category]
                row[category + "_hits"] = sum(map(is_slo_met, group))
                for label, count in stats[category].items():
                    row[category + "_" + label] = count
            for name, attr in LATENCY.items():
                row[name + "_misses"] = sum(timing_checks(r).get(name) is False for r in records)
                times = [1000 * getattr(r, attr) for r in records if getattr(r, attr) is not None]
                row[name + "_missing"] = len(records) - len(times)
                row[name] = float(np.percentile(times, 95))
                pooled[run["policy"]][name].extend(times)
            rows.append(row)
    changes = {frozenset(k.split(" vs ")): v for k, v in data["changed_sequences"].items()}
    return rows, changes, pooled


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path)
    local = parser.parse_args().local
    with combined(sources()) as root:
        rows, changes, pooled = evaluate(root, local)
    result = summarize(rows, changes, pooled)
    write(Path("experiments/slack_gpu.csv"), rows)
    Path("experiments/slack_stats.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
