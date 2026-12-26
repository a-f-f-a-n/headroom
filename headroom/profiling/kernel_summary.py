"""Aggregate Chrome trace durations from PyTorch worker processes."""

import gzip
import json
import shutil
from collections import Counter


def summarize_events(events):
    kernels = Counter()
    counts = Counter()
    runtime = Counter()
    intervals = []
    for e in events:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        name = e.get("name", "unknown")
        if e.get("cat") == "kernel":
            counts[name] += 1
            kernels[name] += e["dur"]
            intervals.append((e["ts"], e["ts"] + e["dur"]))
        if e.get("cat") == "cuda_runtime":
            runtime[name] += e["dur"]
    intervals.sort()
    busy = 0
    span = 0
    if intervals:
        end = intervals[0][0]
        for a, b in intervals:
            busy += max(0, b - max(a, end))
            end = max(end, b)
        span = end - intervals[0][0]
    return dict(
        kernel_count=sum(counts.values()),
        summed_kernel_us=sum(kernels.values()),
        kernel_union_us=busy,
        first_to_last_kernel_us=span,
        top_kernels=[dict(name=k, count=counts[k], us=v) for k, v in kernels.most_common(15)],
        cuda_runtime_us=dict(runtime.most_common(15)),
    )


def summarize_profiles(folder):
    out = []
    for trace in sorted(folder.rglob("*.json*")):
        opener = gzip.open if trace.suffix == ".gz" else open
        with opener(trace, "rt") as f:
            out.append(summarize_events(json.load(f)["traceEvents"]))
    return dict(traces=out, nsys_available=bool(shutil.which("nsys")))
