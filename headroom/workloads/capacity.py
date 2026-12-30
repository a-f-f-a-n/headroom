"""Finite load steps and exact public trace lengths, without original user text."""

import csv
import random
from dataclasses import replace
from pathlib import Path

from headroom.workloads.graded import graded

RATES = (1, 2, 4, 5, 6, 8, 10, 12)


A100_RATES = (4, 6, 8, 12, 16, 24, 32, 48, 64)
SUSTAINED_RATES = (4, 5, 6)
WINDOW_SECONDS = 72


def capacity(cfg):
    rates = A100_RATES if cfg.workload_mode == "a100" else RATES
    size, extra = divmod(cfg.num_prompts, len(rates))
    if cfg.workload_mode == "sustained":
        windows = [(r, r * WINDOW_SECONDS) for r in SUSTAINED_RATES]
        if sum(n for _, n in windows) != cfg.num_prompts:
            raise ValueError("Sustained test requires 1080 requests")
    elif extra or not size:
        raise ValueError("Use equal-sized rate windows")
    else:
        windows = [(r, size) for r in rates]
    rows = []
    start = 0.0
    for index, (rate, size) in enumerate(windows):
        phase = replace(
            cfg,
            workload_mode="graded_holdout",
            num_prompts=size,
            seed=cfg.seed * 100 + index,
            arrival_rate_rps=rate,
        )
        for item in graded(phase):
            item["request_id"] = item["request_id"] + f"-r{rate}"
            item["arrival_time_s"] += start
            item["regime_phase"] = str(rate)
            rows.append(item)
        start += size / rate + 9
    return rows


def replay(cfg):
    with Path("configs/transfer.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["source"] == cfg.workload_mode][: cfg.num_prompts]
    if len(data) != cfg.num_prompts or not cfg.fixed_output_length:
        raise ValueError("Trace replay requires fixed work and enough records")
    span = float(data[-1]["time"]) - float(data[0]["time"])
    scale = (len(data) - 1) / (cfg.arrival_rate_rps * span)
    rng = random.Random(cfg.seed)
    rows = []
    for i, r in enumerate(data):
        n = int(r["prompt"])
        long = n >= 1024
        rows.append(
            dict(
                request_id=f"{'lng' if long else 'int'}-{i:04d}",
                arrival_time_s=(float(r["time"]) - float(data[0]["time"])) * scale,
                workload_class="long_context" if long else "interactive",
                prompt="",
                prompt_token_ids=[rng.randrange(1000, 30000) for _ in range(n)],
                enable_thinking=False,
                max_tokens=int(r["output"]),
                ignore_eos=True,
            )
        )
    return rows
