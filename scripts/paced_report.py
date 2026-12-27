"""Audit v3 scheduler ceilings and paired answers on the verified T4 campaign."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks.deadlines import summarize
from benchmarks.mixed import V2
from headroom.types import RequestRecord
from scripts.campaign_report import paired, report


def limits(events):
    steps = [r for r in events if r["event"] == "step"]
    if not steps or any(not 0 <= s["scheduled_tokens"] <= s["token_limit"] <= 2048 for s in steps):
        raise ValueError("Missing or violated step limit")
    capped = [s for s in steps if s["token_limit"] < 2048]
    return dict(
        steps=len(steps),
        reduced=len(capped),
        binding=sum(s["scheduled_tokens"] == s["token_limit"] for s in capped),
    )


def audit(root, local=None, partial=False):
    result = report(root, local, partial)
    rows = result["runs"]
    by_seed = {}
    with ZipFile(root / "artifacts.zip") as z:
        for key, run in rows.items():
            with z.open(key + "/trace.jsonl") as f:
                run["limits"] = limits(map(json.loads, f))
            with z.open(key + "/records.jsonl") as f:
                records = [RequestRecord(**json.loads(line)) for line in f]
            run["classes"] = {
                k: summarize([r for r in records if r.workload_class == k])
                for k in sorted({r.workload_class for r in records})
            }
            if key.startswith("mixed"):
                by_seed.setdefault(run["seed"], {})[run["policy"]] = run
    if not partial:
        if set(by_seed) != set(range(511, 516)) or len(rows) != 12:
            raise ValueError("Incomplete paired design")
        result["mixed_v3_minus_v2"] = {
            metric: paired(
                [
                    by_seed[s]["adaptive_v3"][metric] - by_seed[s][V2][metric]
                    for s in sorted(by_seed)
                ]
            )
            for metric in (
                "goodput",
                "correct_goodput",
                "slo_passes",
                "truncated",
                "ttft_p95_s",
                "tpot_p95_s",
                "output_tokens",
            )
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.local, args.partial), indent=2, allow_nan=False))
