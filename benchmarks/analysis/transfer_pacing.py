"""Audit matched v4 traces and independent synchronous probe gaps, without GPU access."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

from headroom.engine.step_cost import StepCost
from headroom.metrics.collector import is_slo_met
from headroom.types import RequestRecord


def gaps(events):
    """Pure single-stream synchronous steps with a continuing decode."""
    steps = [e for e in events if e["event"] == "step"]
    for s, following in zip(steps, steps[1:], strict=False):
        ids = s["ready_decodes"]
        if (
            len(ids) == 1
            and s["allocations"] == {ids[0]: 1}
            and ids[0] in following["allocations"]
            and following["step"] == s["step"] + 1
        ):
            yield 1000 * (following["monotonic_s"] - s["monotonic_s"])


def audit(device):
    root = Path(f"results/gpu_{device}_web")
    ledger = json.loads((root / "usage.json").read_text())
    path = root / "artifacts.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != ledger["sha256"]:
        raise ValueError("Archive digest mismatch")
    groups = defaultdict(list)
    waits = defaultdict(list)
    paired = defaultdict(dict)
    probes = defaultdict(list)
    with ZipFile(path) as z:
        for key, job in ledger["jobs"].items():
            if job["policy"] == "fcfs":
                continue
            fitted = job.get("calibrate", False)
            label = job["model"], device if fitted else "t4"
            events = list(map(json.loads, z.open(key + "/trace.jsonl")))
            start = min(
                e["monotonic_s"]
                for e in events
                if e["event"] == "enqueue" and not e["request_id"].startswith("warmup")
            )
            steps = [s for s in events if s["event"] == "step" and s["monotonic_s"] >= start]
            if any(b["step"] != a["step"] + 1 for a, b in zip(steps, steps[1:], strict=False)):
                raise ValueError("Sampled steps")
            groups[label].extend(steps)
            for r in map(json.loads, z.open(key + "/records.jsonl")):
                paired[job["model"], job["seed"], r["request_id"]][fitted] = RequestRecord(**r)
                waits[label].append(1000 * (r["first_scheduled_time_s"] - r["arrival_time_s"]))
            if fitted:
                cost = StepCost(json.loads(z.read(key + "/profile.json")))
                observed = list(gaps(map(json.loads, z.open(key + "/probe.jsonl"))))
                probes[job["model"]].append((cost.predict(0, 1, 0.5), median(observed)))
                print(
                    device,
                    key,
                    job["model"],
                    "one decoder: extrapolated ms, synchronous median gap ms, count",
                    round(cost.predict(0, 1, 0.5), 2),
                    round(median(observed), 2),
                    len(observed),
                )
    for model in sorted({key[0] for key in paired}):
        samples = probes[model]
        if len(samples) != 3:
            raise ValueError("Expected three independent profiles per model")
        print(
            device,
            model,
            "one decoder MAE vs synchronous median gap (extrapolated, other two probes)",
            round(mean(abs(x - y) for x, y in samples), 3),
            round(
                mean(
                    abs(y - mean(v for j, (_, v) in enumerate(samples) if j != i))
                    for i, (_, y) in enumerate(samples)
                ),
                3,
            ),
        )
        pairs = [(v[False], v[True]) for k, v in paired.items() if k[0] == model]
        if any(a.metadata["output_ids"] != b.metadata["output_ids"] for a, b in pairs):
            print(device, model, "output sequences differ")
        print(
            device,
            model,
            "original to fitted deadline transitions",
            Counter((a.workload_class, is_slo_met(a), is_slo_met(b)) for a, b in pairs),
        )
        print(
            "mean first-token delta ms",
            round(mean((b.ttft_s - a.ttft_s) * 1000 for a, b in pairs), 2),
        )
    for label, steps in groups.items():
        busy = [s for s in steps if s["mode"] in ("mixed", "recover")]
        mixed = sum(
            v for s in busy for k, v in s["allocations"].items() if k not in s["ready_decodes"]
        )
        recover = sum(s["mode"] == "recover" for s in busy)
        print(
            device,
            *label,
            "recover/contested, median backlog ms, mixed prompt tokens, mean first schedule delay ms, age blocks",
            f"{recover}/{len(busy)}",
            round(median(s["backlog_ms"] for s in busy), 1),
            mixed,
            round(mean(waits[label]), 1),
            sum(s["blocked_for_age"] for s in steps),
        )


if __name__ == "__main__":
    for gpu in ("l4", "a100"):
        audit(gpu)
