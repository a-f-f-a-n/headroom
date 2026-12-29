"""Tables for the measured scheduling study. Keep independent trials separate."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from benchmarks.analysis.step_fidelity import ROOT
from benchmarks.plots.decoder_view import NAMES
from benchmarks.reports.regression import FIRST, SEEDS, V2, V3
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import answer_complete, is_slo_met, timing_checks
from headroom.types import RequestRecord


def read_csv(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def stats(runs, requests):
    keys = {r["key"] for r in runs}
    rows = [r for r in requests if r["key"] in keys]
    if len(rows) != sum(int(r["n"]) for r in runs):
        raise ValueError("Missing request data")

    def total(k):
        return sum(int(r[k]) for r in rows)

    def avg(k):
        return mean(float(r[k]) for r in runs)

    return dict(
        n=len(rows),
        hits=total("passed"),
        first=len(rows) - total("pass_ttft"),
        pace=len(rows) - total("pass_tpot"),
        end=len(rows) - total("pass_e2e"),
        mean_goodput=avg("goodput"),
        mean_running=avg("mean_running"),
        omitted=total("missed"),
        at_cap=sum(int(r["missed_at_cap"]) for r in runs),
        ready=sum(int(r["ready"]) for r in runs),
        skipped_requests=sum(int(r["missed"]) > 0 for r in rows),
        max_streak=max(int(r["max_streak"]) for r in rows),
        p95_first_ms=1000 * avg("ttft_p95_s"),
        p95_pace_ms=1000 * avg("tpot_p95_s"),
        median_worst_gap_ms=float(np.median([1000 * float(r["max_chunk_gap"]) for r in rows])),
        short_miss=sum(1 - int(r["passed"]) for r in rows if r["cls"] == "interactive"),
        doc_miss=sum(1 - int(r["passed"]) for r in rows if r["cls"] == "long_context"),
    )


def compare(runs, requests):
    for policy in NAMES:
        subset = [r for r in runs if r["key"].startswith("factor") and r["policy"] == policy]
        if sorted(int(r["seed"]) for r in subset) != list(SEEDS):
            raise ValueError("Missing policy")
        yield dict(policy=policy, **stats(subset, requests))


def bucket(runs, requests):
    codes = {r["key"]: r for r in runs if r["policy"] == V3 and r["key"].startswith("factor")}
    groups = defaultdict(list)
    for r in requests:
        if r["key"] in codes:
            groups["skipped" if int(r["missed"]) else "served"].append(r)
    for label, items in sorted(groups.items()):
        yield dict(
            group=label,
            n=len(items),
            passed=sum(int(r["passed"]) for r in items),
            median_gap_ms=float(np.median([1000 * float(r["max_chunk_gap"]) for r in items])),
            median_skipped_step_ms=float(np.median([float(r["skipped_step_ms"]) for r in items])),
        )


def raw(root, key):
    with ZipFile(Path("results") / root / "artifacts.zip") as z:
        manifest = json.loads(z.read(key + "/manifest.json"))
        with z.open(key + "/records.jsonl") as f:
            return manifest, {
                r.request_id: r for r in (RequestRecord(**json.loads(line)) for line in f)
            }


def paired_outputs(root, key, base):
    m, rows = raw(root, key)
    ref, ref_rows = base
    if (
        m["prompts"] != ref["prompts"]
        or m["revision"] != ref["revision"]
        or set(rows) != set(ref_rows)
    ):
        raise ValueError("Unmatched prompts or model")
    return {
        k: int(r.metadata["output_ids"] != ref_rows[k].metadata["output_ids"])
        for k, r in rows.items()
    }


def isolation():
    base = raw("gpu_paced", "mixed511-0")
    if base[0]["config"]["policy_label"] != V2:
        raise ValueError("Wrong comparator")
    changed = paired_outputs("gpu_regression", "alone-0", base)
    alone = raw("gpu_regression", "alone-0")[1]
    if any(
        a.completion_time_s > b.arrival_time_s
        for a, b in zip(list(alone.values())[:-1], list(alone.values())[1:], strict=True)
    ):
        raise ValueError("Isolated executions overlap")
    for k, a in alone.items():
        for env, r in (("isolated", a), ("concurrent", base[1][k])):
            yield dict(
                id=k,
                cls=r.workload_class,
                mode=env,
                changed=changed[k],
                completed=int(answer_complete(r)),
                passed=int(is_slo_met(r)),
                output=r.output_tokens,
                reasoning=r.reasoning_tokens,
                ttft=r.ttft_s,
                ttfat=r.ttfat_s,
                tpot=r.tpot_s,
                elapsed=r.e2e_latency_s,
                misses=" ".join(c for c, p in timing_checks(r).items() if not p),
            )


def limits(runs, requests):
    subset = [r for r in runs if r["policy"] == V3 and r["seed"] == "510"]
    if sorted(int(r["seqs"]) for r in subset) != [1, 2, 4, 8, 16, 32]:
        raise ValueError("Incomplete concurrency sweep")
    base = raw("gpu_regression", next(r["key"] for r in subset if r["seqs"] == "32"))
    for r in sorted(subset, key=lambda r: int(r["seqs"])):
        changed = paired_outputs("gpu_regression", r["key"], base)
        yield dict(seqs=r["seqs"], changed=sum(changed.values()), **stats([r], requests))


def plot(runs, summary, caps):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), layout="constrained")
    a, b = axes
    for i, r in enumerate(summary):
        p = r["policy"]
        color = "#a8481d" if p in (V3, "paced_only") else "#096f69" if p == FIRST else "#486073"
        xs = [
            int(v["slo_passes"]) for v in runs if v["policy"] == p and v["key"].startswith("factor")
        ]
        a.hlines(i, min(xs), max(xs), color=color, alpha=0.55, lw=1.6)
        a.scatter(xs, [i] * len(xs), color=color, s=20, alpha=0.6)
        a.scatter([mean(xs)], [i], color=color, s=68, edgecolor="white", marker="D")
    a.set_yticks(range(len(NAMES)), list(NAMES.values()))
    a.invert_yaxis()
    a.set_xlim(0, 96)
    a.margins(y=0.16)
    a.set_xlabel("Answers on time out of 96")
    a.set_title("Five matched workloads", loc="left")
    b.set_title("Concurrency sweep on seed 510", loc="left")
    for k, label, color in (
        ("first", "First token", "#096f69"),
        ("pace", "Generation pace", "#a8481d"),
        ("hits", "All deadlines", "#486073"),
    ):
        b.plot(
            [r[k] if k == "hits" else 96 - r[k] for r in caps],
            label=label,
            color=color,
            marker="o",
            ms=4,
        )
    b.set_xticks(range(len(caps)), [r["seqs"] for r in caps])
    b.set_xlabel("Maximum active sequences under v3")
    b.set_ylabel("Requests meeting target")
    b.set_ylim(0, 100)
    b.legend(fontsize=8, loc="best", framealpha=0.9)
    for ax in axes:
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax == a else "y", alpha=0.28)
    fig.savefig(ROOT / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    runs = read_csv("runs.csv")
    requests = read_csv("requests.csv")
    summary = list(compare(runs, requests))
    caps = list(limits(runs, requests))
    write(ROOT / "summary.csv", summary)
    write(ROOT / "concurrency.csv", caps)
    write(ROOT / "isolated.csv", list(isolation()))
    write(ROOT / "skips.csv", list(bucket(runs, requests)))
    plot(runs, summary, caps)
