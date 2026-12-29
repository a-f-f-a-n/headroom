"""Open-loop, disjoint Azure conversation windows. See docs/protocol.md."""

import csv
from datetime import datetime
from pathlib import Path

from headroom.types import RequestSpec


def azure(window: int, rate: float | None = None, size: int = 60):
    with Path("configs/azure_sample.csv").open() as f:
        data = list(csv.DictReader(f))[window * size : (window + 1) * size]
    if len(data) != size or window < 0 or (rate is not None and rate <= 0):
        raise ValueError("Invalid trace window or rate")
    times = [datetime.fromisoformat(row["TIMESTAMP"]) for row in data]
    offsets = [(t - times[0]).total_seconds() for t in times]
    if offsets != sorted(offsets):
        raise ValueError("Trace must be ordered")
    scale = (size - 1) / rate / offsets[-1] if rate else 1
    return [
        RequestSpec(
            f"azure-{i + size * window}",
            t * scale,
            int(row["ContextTokens"]),
            int(row["GeneratedTokens"]),
        )
        for i, (t, row) in enumerate(zip(offsets, data, strict=True))
    ]
