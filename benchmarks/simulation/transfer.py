"""Out-of-sample traffic comparison, no generation or text quality inference."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import mean

from benchmarks.simulation.mixed import BASE, policy_for
from benchmarks.simulation.sweep import simulate, write
from headroom.metrics.collector import is_slo_met
from headroom.types import RequestSpec

SAMPLE = Path("configs/transfer.csv")
POLICIES = (*BASE[:5], "adaptive_v3")
SOURCES = ("azure", "burst")
RATES = (0.3, 1, 4)
BLOCKS = (128, 384)


def extract(azure, burst):
    rows = []
    for source, path in zip(SOURCES, (azure, burst), strict=True):
        count = 0
        with path.open() as f:
            for index, r in enumerate(csv.DictReader(f), 1):
                if source == "azure":
                    if index <= 600:
                        continue
                    t = (
                        datetime.fromisoformat(r["TIMESTAMP"]) - datetime(2023, 1, 1)
                    ).total_seconds()
                    p, o = int(r["ContextTokens"]), int(r["GeneratedTokens"])
                else:
                    t = float(r["Timestamp"])
                    p, o = int(r["Request tokens"]), int(r["Response tokens"])
                if min(p, o) <= 0:
                    continue
                if count == 0:
                    first = t
                rows.append(dict(source=source, index=index, time=t - first, prompt=p, output=o))
                count += 1
                if count == 600:
                    break
        if count != 600:
            raise ValueError("Insufficient data")
    return rows


def window(source, index, rate):
    with SAMPLE.open() as f:
        rows = [r for r in csv.DictReader(f) if r["source"] == source][
            index * 60 : (index + 1) * 60
        ]
    times = [float(r["time"]) for r in rows]
    if len(times) != 60 or times != sorted(times) or times[-1] == times[0] or rate <= 0:
        raise ValueError("Invalid arrival window")
    return [
        RequestSpec(
            source + r["index"],
            (t - times[0]) * 59 / (rate * (times[-1] - times[0])),
            int(r["prompt"]),
            int(r["output"]),
        )
        for r, t in zip(rows, times, strict=True)
    ]


def job(settings):
    source, index, rate, blocks, policy = settings
    specs = window(source, index, rate)
    result = simulate(specs, blocks, policy_for(policy))
    rows = result.records
    hits = sum(map(is_slo_met, rows))
    return dict(
        source=source,
        window=index,
        rate=rate,
        blocks=blocks,
        policy=policy,
        goodput=hits / result.total_time_s,
        attainment=hits / len(rows),
        failed=sum(r.status != "completed" for r in rows),
        preemptions=sum(r.num_preemptions for r in rows),
        lost=sum(r.recomputed_tokens for r in rows),
        peak_kv=result.peak_kv_occupancy,
    )


def summary(rows):
    for source, blocks, policy in product(SOURCES, BLOCKS, POLICIES):
        subset = [
            r
            for r in rows
            if r["source"] == source and r["blocks"] == blocks and r["policy"] == policy
        ]
        if len(subset) != len(RATES) * 10:
            raise ValueError("Incomplete grid")
        yield dict(
            source=source,
            blocks=blocks,
            policy=policy,
            **{
                k: mean(r[k] for r in subset)
                for k in ("goodput", "attainment", "failed", "preemptions", "lost")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", nargs=2, type=Path)
    args = parser.parse_args()
    if args.extract:
        write(SAMPLE, extract(*args.extract))
    else:
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(job, product(SOURCES, range(10), RATES, BLOCKS, POLICIES)))
        write(Path("experiments/transfer.csv"), rows)
        write(Path("experiments/transfer_summary.csv"), list(summary(rows)))
