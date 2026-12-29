"""Compare stock async and calibrated async v4 on a local GPU or saved pair."""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from benchmarks.pilot import compare
from benchmarks.reports.capacity_report import describe, passes
from headroom.metrics.collector import load_records_jsonl

POLICIES = ("fcfs", "guarded_v4_table")


def check(stock: Path, candidate: Path):
    """Check matching controls before comparing policies, keeping divergent outputs."""
    changes = compare(stock, candidate)
    report = {"changed_outputs": len(changes), "policies": {}}
    for directory, policy in zip((stock, candidate), POLICIES, strict=True):
        manifest = json.loads((directory / "manifest.json").read_text())
        cfg = manifest["config"]
        if (
            cfg["policy_label"] != policy
            or not cfg["async_scheduling"]
            or bool(cfg["scheduler_cls"]) != (policy != "fcfs")
            or cfg["workload_mode"] not in ("graded_holdout", "mixed_lookup", "azure", "burst")
        ):
            raise ValueError("Expected stock async and Headroom async single-rate pilots")
        records = load_records_jsonl(directory / "records.jsonl")
        ids = {p["request_id"] for p in manifest["prompts"]}
        if (
            len(ids) != cfg["num_prompts"]
            or len(ids) < 2
            or ids != {r.request_id for r in records}
            or len(records) != len(ids)
            or any(r.status != "completed" or r.ttft_s is None for r in records)
        ):
            raise ValueError("Missing, failed or incomplete requests")
        fixed = cfg["fixed_output_length"]
        if fixed:
            lengths = {p["request_id"]: p["max_tokens"] for p in manifest["prompts"]}
            if any(r.output_tokens != lengths[r.request_id] for r in records):
                raise ValueError("Incomplete fixed work")
        stats, _ = describe(records, cfg["arrival_rate_rps"], 0, fixed)
        stats["strict_pass"] = None if fixed else passes([stats])
        report["policies"][policy] = stats
        report.update(
            gpu=manifest["gpu"],
            model=cfg["model"],
            commit=manifest["commit"],
            seed=cfg["seed"],
            workload=cfg["workload_mode"],
        )
    return report


def commands(output, workload, model, requests, rate, seed, kv_mib):
    if requests < 2 or rate <= 0 or kv_mib <= 0 or (workload == "mixed_lookup" and requests % 3):
        raise ValueError("Use positive load, at least two requests and complete mixed triples")
    order = list(POLICIES)
    random.Random(seed).shuffle(order)
    for policy in order:
        yield [
            sys.executable,
            "-m",
            "benchmarks.pilot",
            "--policy",
            policy,
            "--async-scheduling",
            "--model",
            model,
            "--workload",
            workload,
            "--requests",
            str(requests),
            "--rate",
            str(rate),
            "--kv-mib",
            str(kv_mib),
            "--seed",
            str(seed),
            "--interactive",
            "256",
            "--reasoning",
            "2048",
            "--output",
            str(output / policy),
            *(["--fixed"] if workload in ("azure", "burst") else []),
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path, nargs=2, metavar=("STOCK", "V4"))
    mode.add_argument("--output", type=Path, help="New directory for two local GPU runs")
    parser.add_argument(
        "--workload",
        choices=["graded_holdout", "mixed_lookup", "azure", "burst"],
        default="mixed_lookup",
    )
    parser.add_argument("--model", choices=["0.6B", "1.7B", "4B"], default="0.6B")
    parser.add_argument("--requests", type=int, default=18)
    parser.add_argument("--rate", type=float, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--kv-mib", type=int, default=960)
    args = vars(parser.parse_args())
    pair = args.pop("check")
    if pair is None:
        output = args["output"]
        jobs = list(commands(**args))
        output.mkdir(parents=True, exist_ok=False)
        for cmd in jobs:
            subprocess.run(cmd, check=True, timeout=1800)
        pair = [output / p for p in POLICIES]
    result = json.dumps(check(*pair), indent=2, allow_nan=False)
    if args["output"]:
        (args["output"] / "comparison.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
