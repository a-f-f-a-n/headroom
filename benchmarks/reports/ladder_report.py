"""Reconstruct matched T4 results from verified per-assignment checkpoints."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from benchmarks.campaign import plan, verify_campaign
from benchmarks.mixed_probe import matrix
from benchmarks.mixed_probe import measure as probe_measure
from benchmarks.quality.client_scores import scores
from benchmarks.reports.slack_report import LATENCY, METRICS, paired
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import timing_checks
from headroom.types import RequestRecord
from scripts.campaign_report import measure


def label(job):
    return job["policy"] + ("_async" if job.get("async_scheduling") else "")


def probe(z):
    measured = list(
        probe_measure(map(json.loads, z.open("probe/trace.jsonl")), [(4, 128, 128), *matrix(2)])
    )[1:]
    reported = list(csv.DictReader(z.read("probe/mixed.csv").decode().splitlines()))
    for actual, original in zip(measured, reported, strict=True):
        for name, value in actual.items():
            if isinstance(value, float):
                if abs(value - float(original[name])) > 1e-6:
                    raise ValueError("Probe measurement mismatch")
            elif ("" if value is None else str(value)) != original[name]:
                raise ValueError("Probe shape mismatch")
    return measured


def probe_summary(rows):
    result = {}
    for name, group in [
        ("all", rows),
        ("small", [r for r in rows if r["target_prompt"] <= 256]),
        ("large", [r for r in rows if r["target_prompt"] > 256]),
    ]:
        matched = [r for r in group if r["matched"]]
        result[name] = dict(offered=len(group), matched=len(matched))
        if not matched:
            continue
        for kind in ("base", "table"):
            err = np.array(
                [
                    (
                        r["predicted_ms"]
                        if kind == "table"
                        else 6.9314
                        + 6.0149
                        + 1.2597 * r["decoders"]
                        + 6.9307 * r["kv"]
                        + 0.1897 * r["prompt"]
                    )
                    - r["gap_ms"]
                    for r in matched
                ]
            )
            result[name][kind] = dict(
                bias=float(err.mean()),
                mae=float(abs(err).mean()),
                p95_under=float(np.percentile(-err, 95)),
            )
    return result


def trial(z, key, job, tok):
    manifest = json.loads(z.read(key + "/manifest.json"))
    records = [RequestRecord(**json.loads(line)) for line in z.open(key + "/records.jsonl")]
    summary = json.loads(z.read(key + "/summary.json"))
    run = measure(records, manifest, summary, tok)
    row = dict(key=key, policy=label(job), seed=job["seed"])
    for m in [
        "n",
        "slo_passes",
        "goodput",
        "failed",
        "truncated",
        "preemptions",
        "seconds",
        "output_tokens",
    ]:
        row[m] = run[m]
    parsed = scores(records, manifest, tok)["all"]
    if parsed["raw"] != run["correct"]:
        raise ValueError("Grading mismatch")
    row.update(
        parsed,
        attainment=100 * run["slo_passes"] / run["n"],
        parsed_goodput=parsed["timely"] / run["seconds"],
    )
    for name, attr in LATENCY.items():
        values = [1000 * getattr(r, attr) for r in records if getattr(r, attr) is not None]
        row[name] = float(np.percentile(values, 95))
        row[name + "_missing"] = len(records) - len(values)
        row[name + "_misses"] = sum(timing_checks(r).get(name) is False for r in records)
    return row, {r.request_id: r.metadata["output_ids"] for r in records}


def aggregate(rows, outputs):
    by_policy = defaultdict(dict)
    for r in rows:
        group = by_policy[r["policy"]]
        if r["seed"] in group:
            raise ValueError("Duplicate result")
        group[r["seed"]] = r
    policies = {}
    contrasts = {}
    for name, group in by_policy.items():
        g = list(group.values())
        policies[name] = dict(
            seeds=sorted(group),
            means={m: mean(r[m] for r in g) for m in METRICS if all(r[m] is not None for r in g)},
            totals={
                k: sum(r[k] for r in g)
                for k in [
                    "n",
                    "slo_passes",
                    "failed",
                    "truncated",
                    "preemptions",
                    "raw",
                    "accepted",
                    "parsed",
                    "timely",
                    "incomplete",
                    *[m + "_misses" for m in LATENCY],
                ]
                if all(r[k] is not None for r in g)
            },
            joint_runs=sum(r["ttft"] < 300 and r["attainment"] >= 99 for r in g),
        )
    for left, right in combinations(sorted(by_policy), 2):
        if left.startswith("fcfs") != right.startswith("fcfs"):
            continue
        a, b = by_policy[left], by_policy[right]
        seeds = sorted(a.keys() & b.keys())
        if not seeds:
            continue
        changes = []
        for seed in seeds:
            first, second = outputs[a[seed]["key"]], outputs[b[seed]["key"]]
            if first.keys() != second.keys():
                raise ValueError("Request IDs differ")
            changes.append(sum(v != second[k] for k, v in first.items()))
        fields = {
            m: paired([b[i][m] - a[i][m] for i in seeds])
            for m in METRICS
            if all(a[i][m] is not None and b[i][m] is not None for i in seeds)
        }
        contrasts[right + " minus " + left] = dict(
            seeds=seeds, changed_by_seed=changes, changed=sum(changes), **fields
        )
    return dict(policies=policies, contrasts=contrasts)


def evaluate(roots, local=None, partial=False):
    from transformers import AutoTokenizer

    expected = plan("ladder")
    rows = []
    outputs = {}
    failed = {}
    measured = []
    done = set()
    controls = {}
    tok = None
    commit = None
    interrupted = []
    assignments = {}
    for root in roots:
        ledger = json.loads((root / "usage.json").read_text())
        commit = commit or ledger["commit"]
        if ledger["commit"] != commit:
            raise ValueError("Different scheduler snapshots")
        path = root / "artifacts.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != ledger["sha256"]:
            raise ValueError("Digest mismatch")
        with ZipFile(path) as z:
            jobs = {}
            for k in ledger["finished"]:
                if expected[k] != ledger["jobs"][k] or k in jobs:
                    raise ValueError("Unexpected trial")
                if k + "/failure.json" in z.namelist():
                    failed[root.name + "/" + k] = json.loads(z.read(k + "/failure.json"))
                else:
                    jobs[k] = expected[k]

            verify_campaign(path, jobs, ledger["commit"])
            for key, job in jobs.items():
                group = key.rsplit("-", 1)[0]
                complete = all(k in jobs for k in expected if k.rsplit("-", 1)[0] == group)
                if complete:
                    if key in done:
                        raise ValueError("Duplicate complete trial")
                    done.add(key)
                    assignments[key] = root.name
                if key == "probe":
                    measured = probe(z)
                    continue
                manifest = json.loads(z.read(key + "/manifest.json"))
                if tok is None:
                    tok = AutoTokenizer.from_pretrained(
                        local / "0.6B" if local else manifest["config"]["model"],
                        revision=manifest["revision"],
                    )
                if controls.setdefault(job["seed"], manifest["prompts"]) != manifest["prompts"]:
                    raise ValueError("Different prompts")
                row, tokens = trial(z, key, job, tok)
                if complete:
                    outputs[key] = tokens
                    rows.append(row)
                else:
                    interrupted.append(dict(row, assignment=root.name))
    missing = sorted(expected.keys() - done)
    if missing and not partial:
        raise ValueError(f"Missing trials {missing}")
    return rows, dict(
        **aggregate(rows, outputs),
        failures=failed,
        missing=missing,
        probe=probe_summary(measured),
        interrupted=interrupted,
        assignments=assignments,
        commit=commit,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    rows, report = evaluate(args.roots, args.local)
    write(Path("experiments/ladder_gpu.csv"), rows)
    Path("experiments/ladder_gpu.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
