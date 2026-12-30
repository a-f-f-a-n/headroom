"""Package numeric replay traces, excluding prompts and generated content."""

import base64
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from dashboard.server import decision
from headroom.engine.vllm_runner import _normalize_vllm_req_id as normalize
from headroom.metrics.collector import is_slo_met
from headroom.types import RequestRecord

ROOT = Path("dashboard")


def replay(z, key):
    def events(name):
        return list(map(json.loads, z.open(f"{key}/{name}.jsonl")))

    records = [RequestRecord(**r) for r in events("records")]
    trace = events("trace") if f"{key}/trace.jsonl" in z.namelist() else []
    admissions = {
        normalize(e["request_id"]): e["monotonic_s"] for e in trace if e["event"] == "enqueue"
    }
    starts = (
        [admissions[r.request_id] - r.metadata["engine_admitted_s"] for r in records]
        if trace
        else [json.loads(z.read(f"{key}/summary.json"))["monotonic_origin_s"]]
    )
    if max(starts) - min(starts) > 0.001:
        raise ValueError("Inconsistent trace clock")
    start = starts[0]
    end = max(r.completion_time_s for r in records)
    steps = [
        decision(e, start)
        for e in trace
        if e["event"] == "step" and start <= e["monotonic_s"] <= start + end
    ]
    gpu = json.loads(z.read(f"{key}/gpu_samples.json"))
    samples = []
    chunks = []
    for r in records:
        prev = 0
        for count, t in r.metadata["stream_chunks"]:
            chunks.append((t, count - prev))
            prev = count
    chunks.sort()
    i = 0
    emitted = 0
    for t in [j / 10 for j in range(int(end * 10) + 1)] + [end]:
        while i < len(chunks) and chunks[i][0] <= t:
            emitted += chunks[i][1]
            i += 1
        completed = [r for r in records if r.completion_time_s <= t]
        util = next(
            (s["utilization_pct"] for s in reversed(gpu) if s["monotonic_s"] <= start + t), None
        )
        samples.append(
            [round(t, 4), util, emitted, len(completed), sum(map(is_slo_met, completed))]
        )
    if emitted != sum(r.output_tokens for r in records):
        raise ValueError("Incomplete stream")
    return dict(steps=steps, samples=samples)


def read_csv(name):
    with Path("experiments", name + ".csv").open() as f:
        return list(csv.DictReader(f))


def build():
    meta = json.loads(Path("experiments/ladder_gpu.json").read_text())
    trials = read_csv("ladder_gpu")
    runs = []
    for row in trials:
        if row["seed"] != "1501" or row["policy"].startswith("fcfs"):
            continue
        key = row["key"]
        root = Path("results", meta["assignments"][key])
        archive = root / "artifacts.zip"
        if (
            hashlib.sha256(archive.read_bytes()).hexdigest()
            != json.loads((root / "usage.json").read_text())["sha256"]
        ):
            raise ValueError("Archive digest mismatch")
        with ZipFile(archive) as z:
            runs.append(dict(policy=row["policy"], **replay(z, key)))
    stats = [
        dict(
            policy=name,
            n=stat["totals"]["n"],
            hits=stat["totals"]["slo_passes"],
            **{k: round(stat["means"][k], 3) for k in ("ttft", "tpot", "goodput", "attainment")},
        )
        for name, stat in meta["policies"].items()
        if not name.startswith("fcfs")
    ]
    transfer = [r for r in read_csv("capacity") if r["workload"] != "capacity"]
    root = Path("results/gpu_capf")
    archive = root / "artifacts.zip"
    if (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        != json.loads((root / "usage.json").read_text())["sha256"]
    ):
        raise ValueError("Mixed trial digest mismatch")
    with ZipFile(archive) as z:
        for r in transfer:
            if r["workload"] != "mixed_lookup":
                continue
            data = replay(z, r["key"])
            if data["samples"][-1][-2:] != [int(r["n"]), int(r["hits"])]:
                raise ValueError("Replay counters disagree with report")
            runs.append(dict(policy="mixed-" + r["policy"], **data))
    return dict(
        runs=runs,
        stats=stats,
        capacity=read_csv("capacity_summary")
        if Path("experiments/capacity_summary.csv").exists()
        else [],
        sustained=read_csv("sustained") if Path("experiments/sustained.csv").exists() else [],
        guarded=read_csv("guarded_sustained_summary"),
        transfer=transfer,
    )


def standalone(target):
    html = (ROOT / "index.html").read_text()
    font = (
        "data:font/woff2;base64," + base64.b64encode((ROOT / "inter.woff2").read_bytes()).decode()
    )
    css = (ROOT / "style.css").read_text().replace("inter.woff2", font)
    html = html.replace('<link rel="stylesheet" href="style.css" />', f"<style>{css}</style>")
    for name in ("data", "app"):
        html = html.replace(
            f'<script src="{name}.js"></script>',
            "<script>" + (ROOT / f"{name}.js").read_text() + "</script>",
        )
    html = html.replace("</body>", "<!--" + Path("LICENSE").read_text() + "--></body>")
    html = html.replace("</body>", "<!--" + (ROOT / "Inter-LICENSE.txt").read_text() + "--></body>")
    if target.suffix == ".zip":
        with ZipFile(target, "w") as z:
            z.writestr(ZipInfo("Headroom.html"), html, compress_type=ZIP_DEFLATED)
    else:
        target.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    import sys

    (ROOT / "data.js").write_text(
        "const DATA=" + json.dumps(build(), separators=(",", ":"), allow_nan=False) + ";\n"
    )
    if len(sys.argv) > 1:
        standalone(Path(sys.argv[1]))
