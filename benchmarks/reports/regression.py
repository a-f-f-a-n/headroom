"""Verified T4 factorial analysis. No remote calls, optional partial checkpoints."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from benchmarks.campaign import plan
from benchmarks.simulation.mixed import V2
from benchmarks.simulation.sweep import write
from headroom.engine.vllm_runner import _normalize_vllm_req_id as normalized
from headroom.metrics.collector import answer_complete, is_slo_met, timing_checks
from headroom.types import RequestRecord
from scripts.campaign_report import paired, report

V3 = "adaptive_v3"
FIRST = "paced_decode_first"
SEEDS = (510, 711, 712, 713, 714)


def service(events, rows):
    """Account only steps involving measured requests. Keep observed scheduler time separate."""
    ids = {r.request_id for r in rows}
    steps = []
    counts = Counter()
    streak = Counter()
    longest = Counter()
    skips = Counter()
    lost = Counter()
    for event in events:
        if event["event"] != "step":
            continue
        ready = {normalized(k) for k in event["ready_decodes"]}
        grants = {normalized(k): n for k, n in event["allocations"].items()}
        if (
            sum(grants.values()) != event["scheduled_tokens"]
            or sum(grants.values()) > event["token_limit"]
        ):
            raise ValueError("Bad allocation accounting")
        if not (ready | grants.keys()) & ids:
            continue
        if (ready | grants.keys()) - ids:
            raise ValueError("Unexpected request in measured step")
        served = ready & grants.keys()
        if any(grants[k] != 1 for k in served):
            raise ValueError("Expected one token per served decode")
        counts.update(served)
        missed = ready - served
        skips.update(missed)
        for k in served:
            streak[k] = 0
        for k in missed:
            streak[k] += 1
            longest[k] = max(streak[k], longest[k])
        steps.append(
            dict(
                at=event["monotonic_s"],
                tick=event["step"],
                ready_ids=ready,
                running=event["num_running"],
                waiting=event["num_waiting"],
                limit=event["token_limit"],
                ready=len(ready),
                granted=len(served),
                missed=len(missed),
                prompt=sum(grants.values()) - len(served),
                kv=event["kv_usage"],
                miss_ids=missed,
            )
        )
    if not steps:
        raise ValueError("No measured steps")
    for i, s in enumerate(steps):
        s["gap_ms"] = 1000 * (steps[i + 1]["at"] - s["at"]) if i + 1 < len(steps) else None
        current = s.pop("ready_ids")
        s["continuous"] = int(
            i + 1 < len(steps)
            and steps[i + 1]["tick"] == s["tick"] + 1
            and bool(current & steps[i + 1]["ready_ids"])
        )
        for k in s.pop("miss_ids"):
            lost[k] += s["gap_ms"] or 0
    for r in rows:
        if not r.num_preemptions and counts[r.request_id] != r.output_tokens - 1:
            raise ValueError(
                f"Unmatched decode count {r.request_id}: {counts[r.request_id]} vs {r.output_tokens - 1}"
            )
    return steps, skips, longest, lost


def trace_summary(steps):
    ready = sum(s["ready"] for s in steps)
    missed = sum(s["missed"] for s in steps)
    return dict(
        steps=len(steps),
        ready=ready,
        missed=missed,
        skip_rate=missed / ready if ready else None,
        missed_at_cap=sum(s["missed"] for s in steps if s["prompt"] + s["granted"] == s["limit"]),
        busy_steps=sum(s["prompt"] > 0 and s["ready"] > 0 for s in steps),
        mean_running=mean(s["running"] for s in steps),
        max_running=max(s["running"] for s in steps),
        mean_limit=mean(s["limit"] for s in steps),
    )


def effects(groups):
    contrasts = defaultdict(list)
    for seed in SEEDS:
        treatments = groups[seed]
        for measure in (
            "slo_passes",
            "goodput",
            "correct_goodput",
            "retrieval_goodput",
            "skip_rate",
            "tpot_p95_s",
            "ttft_p95_s",
            "mean_running",
        ):
            a, b, c, d, e = (
                treatments[p][measure] for p in (V2, "elastic_reserve", "paced_only", V3, FIRST)
            )
            for label, val in {
                "cap": ((c - a) + (d - b)) / 2,
                "reserve": ((b - a) + (d - c)) / 2,
                "interaction": (d - b) - (c - a),
                "v3_minus_v2": d - a,
                "decode_first_minus_v3": e - d,
                "decode_first_minus_v2": e - a,
            }.items():
                contrasts[label, measure].append(val)
    return [
        dict(effect=k, metric=m, fresh_mean=mean(v[1:]), **paired(v))
        for (k, m), v in contrasts.items()
    ]


def analyze(root, local, partial=False):
    audited = report(root, local, partial)
    jobs = plan("regression")
    if not partial and set(audited["runs"]) != set(jobs):
        raise ValueError("Trial mismatch")
    runs = []
    requests = []
    steps = []
    groups = defaultdict(dict)
    with ZipFile(root / "artifacts.zip") as z:
        for key, run in audited["runs"].items():
            cfg = jobs[key]
            if cfg["policy"] != run["policy"] or cfg["seed"] != run["seed"]:
                raise ValueError(key)
            with z.open(key + "/records.jsonl") as f:
                rows = [RequestRecord(**json.loads(line)) for line in f]
            with z.open(key + "/trace.jsonl") as f:
                work, skips, longest, lost = service(map(json.loads, f), rows)
            row = dict(
                key=key,
                seqs=cfg.get("seqs", 32),
                **{k: v for k, v in run.items() if not isinstance(v, dict)},
                **trace_summary(work),
            )
            runs.append(row)
            if key.startswith("factor"):
                groups[run["seed"]][run["policy"]] = row
            for i, s in enumerate(work):
                steps.append(dict(key=key, step=i, **s))
            for r in rows:
                rid = r.request_id
                chunks = r.metadata["stream_chunks"]
                gaps = np.diff([t for _, t in chunks])
                requests.append(
                    dict(
                        key=key,
                        id=rid,
                        cls=r.workload_class,
                        prompt=r.prompt_tokens,
                        output=r.output_tokens,
                        reasoning=r.reasoning_tokens,
                        complete=int(answer_complete(r)),
                        passed=int(is_slo_met(r)),
                        missed=skips[rid],
                        max_streak=longest[rid],
                        skipped_step_ms=lost[rid],
                        ttft=r.ttft_s,
                        ttfat=r.ttfat_s,
                        tpot=r.tpot_s,
                        target=r.tpot_slo_s,
                        max_chunk_gap=max(gaps, default=0),
                        chunks=len(chunks),
                        **{
                            k: int(v)
                            for k, v in (("pass_" + k, v) for k, v in timing_checks(r).items())
                        },
                    )
                )
    if not partial:
        audited["contrasts"] = effects(groups)
    return audited, runs, requests, steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit, runs, requests, steps = analyze(args.root, args.local, args.partial)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (("runs", runs), ("requests", requests), ("steps", steps)):
        write(args.output / (name + ".csv"), table)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
