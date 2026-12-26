"""Summarize verified pilot archives, including runs that failed output parity."""

import argparse
import json
import zipfile
from itertools import combinations
from pathlib import Path

from headroom.metrics.collector import answer_complete, is_slo_met
from headroom.types import RequestRecord
from scripts.colab_pair import OutputDivergence, trials, verify


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def summarize(rows):
    errors = []
    grouped = 0
    for r in rows:
        m = r.metadata
        chunks = m["stream_chunks"]
        grouped += len(chunks) < r.output_tokens
        times = [r.arrival_time_s, m["submitted_s"]]
        if r.policy_name == "fcfs_instrumented":
            times.extend([m.get("engine_admitted_s"), r.first_scheduled_time_s])
        times.append(r.first_token_time_s)
        if r.first_answer_token_time_s is not None:
            times.append(r.first_answer_token_time_s)
        times.append(r.completion_time_s)
        if None in times or times != sorted(times) or m.get("clock_mismatch"):
            errors.append(r.request_id)
    return dict(
        requests=len(rows),
        completed_answers=sum(map(answer_complete, rows)),
        slo_passes=sum(map(is_slo_met, rows)),
        grouped_streams=grouped,
        clock_errors=errors,
        output_tokens=sum(r.output_tokens for r in rows),
        length_stops=[r.request_id for r in rows if r.metadata["finish_reason"] == "length"],
    )


def decoded_boundary(row, tokenizer):
    """Independently decode each cumulative answer chunk until content appears."""
    m = row.metadata
    ids = m["output_ids"]
    start = 0
    if m["enable_thinking"]:
        delimiter = tokenizer.convert_tokens_to_ids("</think>")
        if delimiter not in ids:
            return None
        start = ids.index(delimiter) + 1
    for end, stamp in m["stream_chunks"]:
        if end > start and tokenizer.decode(ids[start:end], skip_special_tokens=True).strip():
            return stamp
    return None


def report(directory, tokenizer_source=None):
    ledger = json.loads((directory / "usage.json").read_text())
    path = directory / "artifacts.zip"
    with zipfile.ZipFile(path) as z:
        repeat = any(n.startswith("fcfs_repeat/") for n in z.namelist())
        parity = True
        try:
            verify(path, ledger["sha256"], ledger["commit"], repeat)
        except OutputDivergence:
            parity = False
        runs = {}
        summaries = {}
        if tokenizer_source:
            from transformers import AutoTokenizer

            manifest = json.loads(z.read("fcfs/manifest.json"))
            tokenizer = AutoTokenizer.from_pretrained(
                manifest["config"]["model"] if tokenizer_source == "hub" else tokenizer_source,
                revision=manifest["revision"],
                trust_remote_code=False,
            )
        for trial in trials(repeat):
            rows = [
                RequestRecord(**json.loads(line))
                for line in z.read(trial + "/records.jsonl").splitlines()
            ]
            runs[trial] = {r.request_id: r.metadata for r in rows}
            summaries[trial] = summarize(rows)
            if tokenizer_source:
                summaries[trial]["decoded_boundary_errors"] = [
                    r.request_id
                    for r in rows
                    if decoded_boundary(r, tokenizer) != r.first_answer_token_time_s
                ]
    comparisons = {}
    for a, b in combinations(runs, 2):
        differences = {}
        for rid, x in runs[a].items():
            y = runs[b][rid]
            i = first_difference(x["output_ids"], y["output_ids"])
            if i is not None or any(x[k] != y[k] for k in ("answer_tokens", "finish_reason")):
                differences[rid] = dict(
                    first_difference_zero_based=i,
                    lengths=[len(m["output_ids"]) for m in (x, y)],
                    termination=[m["finish_reason"] for m in (x, y)],
                    answer_tokens=[m["answer_tokens"] for m in (x, y)],
                )
        comparisons[a + " vs " + b] = differences
    return dict(parity=parity, runs=summaries, differences=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tokenizer", help="hub for pinned revision or a local tokenizer snapshot")
    args = parser.parse_args()
    print(json.dumps(report(args.directory, args.tokenizer), indent=2))
