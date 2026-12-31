"""Leave out one independent transfer probe per model and device."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

from benchmarks.phase_profile import build, observations
from headroom.engine.phase_guard import PhaseCost
from headroom.engine.step_cost import StepCost


def validate(device):
    root = Path(f"results/gpu_{device}_web")
    groups = defaultdict(list)
    with ZipFile(root / "artifacts.zip") as archive:
        for key, job in json.loads((root / "usage.json").read_text())["jobs"].items():
            if not job.get("calibrate"):
                continue
            events = list(map(json.loads, archive.open(key + "/probe.jsonl")))
            table = build(archive.read(key + "/mixed.csv").decode(), events)
            groups[job["model"]].append((table, list(observations(events))))
    for size, profiles in groups.items():
        assert len(profiles) == 3
        for kind in ("decode", "prefill"):
            errors = []
            for i, (_, samples) in enumerate(profiles):
                train = [(StepCost(t), PhaseCost(t)) for j, (t, _) in enumerate(profiles) if i != j]
                for phase, n, kv, gap in samples:
                    if phase != kind:
                        continue
                    args = (0, n, kv) if kind == "decode" else (n, 0, kv)
                    errors.append(
                        [
                            abs(gap - median(pair[k].predict(*args) for pair in train))
                            for k in (0, 1)
                        ]
                    )
            print(
                device,
                size,
                kind,
                len(errors),
                *(round(mean(col), 3) for col in zip(*errors, strict=True)),
            )


if __name__ == "__main__":
    for device in ("l4", "a100"):
        validate(device)
