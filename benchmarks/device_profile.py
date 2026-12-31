"""Fit monotone mixed-step timing curves from independent synchronous probes."""

import csv
import json
import subprocess
import sys
from statistics import median


def fit(text):
    rows = [r for r in csv.DictReader(text.splitlines()) if r["matched"] == "True"]
    curves = []
    decoders = []
    for b in sorted({int(r["decoders"]) for r in rows}):
        cells = {}
        for r in rows:
            if int(r["decoders"]) == b:
                cells.setdefault(int(r["prompt"]), []).append(float(r["gap_ms"]))
        if len(cells) < 3:
            continue
        decoders.append(b)
        knots = sorted(cells)
        curve = []
        for n in range(0, 2049, 32):
            hi = next((k for k in knots[1:] if k >= n), knots[-1])
            lo = knots[knots.index(hi) - 1]
            base = median(cells[lo])
            slope = max(0, median(cells[hi]) - base) / (hi - lo)
            curve.append(max(curve[-1] if curve else 0.1, base + (n - lo) * slope))
        curves.append(curve)
    if not curves:
        raise ValueError("Insufficient matched probes")
    return dict(stride=32, decoders=decoders, fill=[0.5], costs=curves)


def profile(root, model, phase=False):
    raw = root / "probe"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.mixed_probe",
            "--output",
            str(raw),
            "--repeats",
            "1",
            "--model",
            model,
        ],
        check=True,
    )
    (raw / "mixed.csv").rename(root / "mixed.csv")
    (raw / "trace.jsonl").rename(root / "probe.jsonl")
    table = fit((root / "mixed.csv").read_text())
    if phase:
        from benchmarks.phase_profile import build

        with (root / "probe.jsonl").open() as events:
            table = build((root / "mixed.csv").read_text(), map(json.loads, events))
    (root / "profile.json").write_text(json.dumps(table))
