"""Fit phase-specific priors from an independent synchronous probe."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from benchmarks.device_profile import fit


def observations(events):
    steps = [e for e in events if e["event"] == "step"]
    for step, nxt in zip(steps, steps[1:], strict=False):
        a = step["allocations"]
        ready = set(step["ready_decodes"])
        if not a or not a.keys() & nxt["allocations"].keys() or nxt["step"] != step["step"] + 1:
            continue
        if any(k.startswith("stream-0-") for k in a):
            continue
        dt = 1000 * (nxt["monotonic_s"] - step["monotonic_s"])
        if not 0 < dt < 1000:
            continue
        if ready == a.keys() and all(n == 1 for n in a.values()):
            phase, n = "decode", len(a)
        elif not ready and len(a) == 1 and sum(a.values()) > 1:
            phase, n = "prefill", sum(a.values())
        else:
            continue
        yield phase, n, step["kv_before"], dt


def build(text, events):
    table = fit(text)
    cells = defaultdict(list)
    for phase, n, kv, gap in observations(events):
        cells[phase, n].append((kv, gap))
    table["decode"] = {}
    table["prefill"] = {}
    for (phase, n), pairs in sorted(cells.items()):
        if len(pairs) < 3:
            continue
        groups = [pairs]
        if phase == "decode":
            buckets = [
                [p for p in pairs if lo <= p[0] < hi]
                for lo, hi in ((0, 0.1), (0.1, 0.4), (0.4, 1.01))
            ]
            groups = [b for b in buckets if len(b) >= 5] or groups
        table[phase][str(n)] = [
            [median(x for x, _ in group), median(y for _, y in group)] for group in groups
        ]
    if not table["decode"] or not table["prefill"]:
        raise ValueError("Missing independent phase samples")
    return table


if __name__ == "__main__":
    with ZipFile("results/gpu_ladder/artifacts.zip") as archive:
        table = build(
            archive.read("probe/mixed.csv").decode(),
            map(json.loads, archive.open("probe/trace.jsonl")),
        )
    Path("headroom/engine/t4_phase.json").write_text(json.dumps(table, indent=2) + "\n")
