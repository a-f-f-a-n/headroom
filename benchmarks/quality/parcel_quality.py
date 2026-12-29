"""Exploratory affirmative-parcel grammar. Never substitute for the exact benchmark."""

import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from benchmarks.analysis.deadlines import read
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import answer_complete, is_slo_met
from scripts.campaign_report import unique_value, visible_answer


def affirmative(answer, parcel, gold):
    if answer == gold:
        return True
    return answer in {
        f"The tag of parcel {parcel} is {gold}.",
        f"The tag of parcel {parcel} is **{gold}**.",
    }


def evaluate(root, tokenizer, prefix):
    with ZipFile(root / "artifacts.zip") as z:
        for key, job, rows in read(root, prefix):
            prompts = {
                x["request_id"]: x for x in json.loads(z.read(key + "/manifest.json"))["prompts"]
            }
            count = Counter()
            for r in rows:
                p = prompts[r.request_id]
                match = re.search(r"What is the tag of parcel (\d+)\?", p["prompt"])
                parcel = match[1]
                answer = visible_answer(r, tokenizer)
                for name, ok in (
                    ("strict", answer == p["gold"]),
                    ("affirmative", affirmative(answer, parcel, p["gold"])),
                    ("value", unique_value(answer, p["gold"])),
                ):
                    count[name] += int(answer_complete(r) and ok)
                    count[name + "_timely"] += int(is_slo_met(r) and ok)
            yield dict(key=key, policy=job["policy"], n=len(rows), **count)


if __name__ == "__main__":
    import argparse

    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path)
    parser.add_argument("--include-regression", action="store_true")
    args = parser.parse_args()
    name = "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(
        args.local / "0.6B" if args.local else name,
        revision=json.loads(Path("configs/qwen3_revisions.json").read_text())[name],
    )
    runs = list(evaluate(Path("results/gpu_paced"), tok, "parcel"))
    if args.include_regression:
        runs.extend(evaluate(Path("results/gpu_regression"), tok, ("factor", "limit")))
    write(Path("experiments/parcel_quality.csv"), runs)
