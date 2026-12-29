"""Exploratory client formatting check. Never changes the original strict scores."""

import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

from benchmarks.simulation.sweep import write
from headroom.metrics.collector import answer_complete, is_slo_met
from headroom.types import RequestRecord
from scripts.campaign_report import report, visible_answer


def extract(prompt, answer):
    target = re.search(r"What is the tag of parcel (\d+)\? Return only the six digits\.$", prompt)
    if not target:
        return None
    if re.fullmatch(r"[0-9]{6}", answer):
        return answer
    match = re.fullmatch(rf"The tag of parcel {target[1]} is (\*\*|)([0-9]{{6}})\1\.", answer)
    return match[2] if match else None


def audit(root, local):
    from transformers import AutoTokenizer

    data = report(root, local)
    with ZipFile(root / "artifacts.zip") as z:
        for key, run in data["runs"].items():
            manifest = json.loads(z.read(key + "/manifest.json"))
            if run["workload"] != "graded_holdout":
                raise ValueError("Parcel trials only")
            tok = AutoTokenizer.from_pretrained(
                local / run["model"].split("-")[-1] if local else run["model"],
                revision=manifest["revision"],
            )
            prompts = {p["request_id"]: p for p in manifest["prompts"]}
            accepted = correct = timely = 0
            for line in z.read(key + "/records.jsonl").splitlines():
                r = RequestRecord(**json.loads(line))
                if not answer_complete(r):
                    continue
                p = prompts[r.request_id]
                value = extract(p["prompt"], visible_answer(r, tok))
                if value is None:
                    continue
                accepted += 1
                if value == p["gold"]:
                    correct += 1
                    timely += int(is_slo_met(r))
            yield dict(
                key=key,
                policy=run["policy"],
                n=run["n"],
                accepted=accepted,
                correct=correct,
                timely_correct=timely,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    write(Path("experiments/v4_format.csv"), list(audit(Path("results/gpu_guarded"), args.local)))
