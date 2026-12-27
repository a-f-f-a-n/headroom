"""Replay the GPU campaign from downloaded archives."""

import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

from benchmarks.campaign import verify_campaign
from headroom.metrics.collector import answer_complete, is_slo_met
from headroom.types import RequestRecord
from scripts.pilot_report import decoded_boundary, summarize


def paired(deltas):
    values = np.array(deltas, dtype=float)
    if len(values) != 5:
        raise ValueError("Require five independent paired seeds")
    means = np.random.default_rng(2026).choice(values, size=(10000, len(values))).mean(axis=1)
    flips = np.array(list(product([-1, 1], repeat=len(values))))
    null = np.abs((flips * values).mean(axis=1))
    return dict(
        sign_flip_p=float(np.mean(null >= abs(values.mean()) - 1e-12)),
        deltas=values.tolist(),
        mean=float(values.mean()),
        ci95=np.percentile(means, [2.5, 97.5]).tolist(),
    )


def unique_value(answer, gold):
    """Exploratory check. Ignore prose, reject conflicting six-digit values."""
    return set(re.findall(r"(?<!\d)\d{6}(?!\d)", answer)) == {gold}


def visible_answer(r, tok):
    """Exclude reasoning through the recorded closing delimiter before grading."""
    return tok.decode(
        r.metadata["output_ids"][r.reasoning_tokens :], skip_special_tokens=True
    ).strip()


def measure(rows, manifest, summary, tok):
    config = manifest["config"]
    prompts = {p["request_id"]: p for p in manifest["prompts"]}
    meta = summary["metrics"]
    duration = meta["makespan_s"]
    fixed = config["fixed_output_length"]
    audit = summarize(rows)
    if audit["clock_errors"] or any(
        decoded_boundary(r, tok) != r.first_answer_token_time_s for r in rows
    ):
        raise ValueError("Time ordering or answer boundary mismatch")
    graded = all("gold" in p for p in prompts.values())
    correct = []
    retrieved = []
    if graded and not fixed:
        for r in rows:
            answer = visible_answer(r, tok)
            if answer_complete(r) and answer == prompts[r.request_id]["gold"]:
                correct.append(r)
            if answer_complete(r) and unique_value(answer, prompts[r.request_id]["gold"]):
                retrieved.append(r)
    rows = sorted(rows, key=lambda r: r.arrival_time_s)

    def waiting(t):
        return sum(r.arrival_time_s < t <= r.first_token_time_s for r in rows)

    lo = rows[len(rows) // 4].arrival_time_s
    hi = rows[3 * len(rows) // 4].arrival_time_s
    result = dict(
        policy=config["policy_label"],
        model=config["model"],
        workload=config["workload_mode"],
        seed=config["seed"],
        n=len(rows),
        seconds=duration,
        output_tokens=meta["output_tokens_total"],
        tokens_per_s=meta["output_tok_per_s"],
        awaiting_first_token_change=waiting(hi) - waiting(lo),
        gpu=summary["gpu"],
        grouped_streams=audit["grouped_streams"],
        preemptions=meta["total_preemptions"] if config["scheduler_cls"] else None,
        peak_kv=meta["peak_kv_occupancy"],
        failed=meta["num_failed"],
        timing_passes=meta["timing_passes"],
        timing_eligible=meta["timing_eligible"],
        scheduler_ms=meta["scheduler_overhead_ms"],
        ttfat_p95_s=meta["ttfat_p95_s"],
        gpu_type=manifest["gpu"].splitlines()[-1],
        **{
            k: meta[k]
            for k in ("ttft_p50_s", "ttft_p95_s", "ttft_p99_s", "e2e_p95_s", "tpot_p95_s")
        },
    )
    if not fixed:
        result.update(
            answers=audit["completed_answers"],
            truncated=len(audit["length_stops"]),
            slo_passes=audit["slo_passes"],
            goodput=audit["slo_passes"] / duration,
            slo_token_goodput=meta["slo_goodput_tok_per_s"],
            by_class=meta["class_slo_attainment"],
        )
        if graded:
            if config["workload_mode"] == "mixed_lookup":
                result["grading"] = {
                    cls: {
                        "exact": sum(r.workload_class == cls for r in correct),
                        "exact_on_time": sum(
                            r.workload_class == cls and is_slo_met(r) for r in correct
                        ),
                        "retrieved": sum(r.workload_class == cls for r in retrieved),
                    }
                    for cls in sorted({r.workload_class for r in rows})
                }
            result.update(
                retrieved=len(retrieved),
                retrieval_goodput=sum(map(is_slo_met, retrieved)) / duration,
                correct=len(correct),
                accuracy=len(correct) / len(rows),
                correct_goodput=sum(map(is_slo_met, correct)) / duration,
            )
    return result


def contrasts(runs):
    by_seed = defaultdict(dict)
    for k, v in runs.items():
        if k.startswith("eval"):
            by_seed[v["seed"]][v["policy"]] = v
    if set(by_seed) not in (set(range(101, 106)), set(range(201, 206))) or any(
        len(g) != 2 for g in by_seed.values()
    ):
        return {}
    return {
        m: paired(
            [by_seed[i]["headroom_adaptive_v2"][m] - by_seed[i]["fcfs"][m] for i in sorted(by_seed)]
        )
        for m in (
            "goodput",
            "correct_goodput",
            "retrieval_goodput",
            "accuracy",
            "ttft_p95_s",
            "e2e_p95_s",
            "awaiting_first_token_change",
        )
    }


def report(root, local=None, partial=False):
    from transformers import AutoTokenizer

    data = json.loads((root / "usage.json").read_text())
    path = root / "artifacts.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != data["sha256"]:
        raise ValueError("Archive hash mismatch")
    jobs = data["jobs"]
    if partial:
        jobs = {key: jobs[key] for key in data["finished"]}
        if not jobs:
            raise ValueError("No finished trials")
    verify_campaign(path, jobs, data["commit"])
    tokenizers = {}
    runs = {}
    groups = defaultdict(dict)
    with zipfile.ZipFile(path) as z:
        for key in jobs:
            manifest = json.loads(z.read(key + "/manifest.json"))
            model = manifest["config"]["model"]
            rev = manifest["revision"]
            if (model, rev) not in tokenizers:
                source = local / model.split("-")[-1] if local else model
                tokenizers[model, rev] = AutoTokenizer.from_pretrained(source, revision=rev)
            rows = [
                RequestRecord(**json.loads(line))
                for line in z.read(key + "/records.jsonl").splitlines()
            ]
            summary = json.loads(z.read(key + "/summary.json"))
            runs[key] = measure(rows, manifest, summary, tokenizers[model, rev])
            groups[key.rsplit("-", 1)[0]][key] = {
                r.request_id: r.metadata["output_ids"] for r in rows
            }
    changed = {
        a + " vs " + b: sum(v != g[b][rid] for rid, v in g[a].items())
        for g in groups.values()
        for a, b in combinations(g, 2)
    }
    out = dict(runs=runs, changed_sequences=changed, heldout_adaptive_minus_stock=contrasts(runs))
    if partial:
        out["partial"] = True
        out["missing_trials"] = sorted(set(data["jobs"]) - set(jobs))
    forced = []
    for name, g in sorted(groups.items()):
        if name.startswith("forced"):
            durations = {runs[k]["policy"]: runs[k]["seconds"] for k in g}
            forced.append(100 * (durations["fcfs_instrumented"] / durations["fcfs"] - 1))
    if len(forced) == 5:
        out["instrumentation_delta_pct"] = paired(forced)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--local", type=Path)
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Report only finished trials from an interrupted campaign",
    )
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.local, args.partial), indent=2, allow_nan=False))
