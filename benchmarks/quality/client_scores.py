"""Conservative, gold-blind client parsing. Preserve strict scores and all denominators."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from benchmarks.quality.parcel_format import extract
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import answer_complete, is_slo_met
from headroom.types import RequestRecord
from scripts.campaign_report import report, visible_answer


def parse(prompt, answer, category):
    if re.fullmatch("[0-9]{6}", answer):
        return answer
    if category != "reasoning":
        return extract(prompt, answer)
    if answer.count(r"\boxed") != 1:
        return None
    box = re.search(r"(\$\$\s*)?\\boxed\{([0-9]{6})\}(?(1)\s*\$\$)\.?\Z", answer)
    if box and set(re.findall(r"(?<!\d)[0-9]{6}(?!\d)", answer)) == {box[2]}:
        return box[2]
    return None


def scores(rows, manifest, tok):
    prompts = {p["request_id"]: p for p in manifest["prompts"]}
    counts = defaultdict(Counter)
    for r in rows:
        p = prompts[r.request_id]
        complete = answer_complete(r)
        text = visible_answer(r, tok) if complete else ""
        value = parse(p["prompt"], text, r.workload_class)
        for label in (r.workload_class, "all"):
            counts[label].update(
                offered=1,
                incomplete=int(not complete),
                raw=int(complete and text == p["gold"]),
                accepted=int(value is not None),
                parsed=int(value == p["gold"]),
                timely=int(value == p["gold"] and is_slo_met(r)),
            )
    return counts


def audit(local):
    from transformers import AutoTokenizer

    tokenizers = {}
    for name in ["gpu_paced", "gpu_paced_remaining", "gpu_v4_transfer", "gpu_guarded"]:
        root = Path("results") / name
        runs = report(root, local, partial=name == "gpu_paced")["runs"]
        with ZipFile(root / "artifacts.zip") as z:
            for key, run in runs.items():
                if run["workload"] not in ("mixed_lookup", "graded_holdout"):
                    continue
                m = json.loads(z.read(key + "/manifest.json"))
                model = run["model"]
                idx = model, m["revision"]
                if idx not in tokenizers:
                    tokenizers[idx] = AutoTokenizer.from_pretrained(
                        local / model.split("-")[-1] if local else model, revision=m["revision"]
                    )
                rows = [
                    RequestRecord(**json.loads(line)) for line in z.open(key + "/records.jsonl")
                ]
                stats = scores(rows, m, tokenizers[idx])
                assert stats["all"]["raw"] == run["correct"]
                for category, counts in stats.items():
                    yield dict(
                        source=name, key=key, policy=run["policy"], category=category, **counts
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path)
    write(Path("experiments/client_scores.csv"), list(audit(parser.parse_args().local)))
