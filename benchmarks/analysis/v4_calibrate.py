"""Build the T4 mixed-step cost table from one assignment, validate on the other."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.analysis.deadlines import read
from benchmarks.reports.regression import service
from benchmarks.reports.slack_archives import combined, sources
from benchmarks.simulation.sweep import write
from headroom.engine.step_cost import StepCost


def samples(root, train):
    with ZipFile(root / "artifacts.zip") as z:
        for key, job, records in read(root, "slack"):
            if (job["seed"] <= 1204) != train:
                continue
            steps = service(map(json.loads, z.open(key + "/trace.jsonl")), records)[0]
            # Old traces log occupancy after allocation. Use only the last
            # known measurement when forecasting the next turn.
            for prior, s in zip(steps, steps[1:], strict=False):
                if prior["tick"] + 1 != s["tick"]:
                    continue
                if s["continuous"] and s["granted"] and s["prompt"]:
                    yield s["prompt"], s["granted"], prior["kv"], s["gap_ms"]


def fit(rows):
    # Residuals relative to the historical prefill slope. Nearest neighbors
    # let sparse cells borrow observations from adjacent batch shapes.
    p, d, kv, dt = np.array(rows).T
    table = dict(
        stride=32, decoders=[1, 2, 3, 4, 6, 8, 12, 16], fill=[0.1, 0.3, 0.5, 0.7, 0.9], costs=[]
    )
    for dec in table["decoders"]:
        for occupancy in table["fill"]:
            fixed = ((kv - occupancy) / 0.15) ** 2 + ((d - dec) / 2) ** 2
            curve = []
            for n in range(0, 1025, table["stride"]):
                distance = fixed + ((p - n) / 48) ** 2
                idx = np.argpartition(distance, 31)[:32]
                cost = np.quantile(dt[idx] + (n - p[idx]) * 0.1897, 0.6)
                curve.append(round(max(1.0, float(cost)), 4))
            table["costs"].append(np.maximum.accumulate(curve).tolist())
    return table


def validate(model, rows):
    for label, group in [
        ("all", rows),
        ("small", [r for r in rows if r[0] <= 256]),
        ("large", [r for r in rows if r[0] > 256]),
    ]:
        for name, estimate in [
            ("v4_base", lambda p, d, k: 6.9314 + 6.0149 + 1.2597 * d + 6.9307 * k + 0.1897 * p),
            ("table", model.predict),
        ]:
            errors = np.array([estimate(p, d, k) - dt for p, d, k, dt in group])
            yield dict(
                group=label,
                model=name,
                n=len(group),
                bias_ms=float(errors.mean()),
                mae_ms=float(abs(errors).mean()),
                p95_under_ms=float(np.percentile(-errors, 95)),
                coverage=float(np.mean(errors >= 0)),
            )


if __name__ == "__main__":
    with combined(sources()) as root:
        table = fit(list(samples(root, True)))
        Path("headroom/engine/t4_mixed.json").write_text(json.dumps(table) + "\n")
        write(
            Path("experiments/v4_cost_check.csv"),
            list(validate(StepCost(table), list(samples(root, False)))),
        )
