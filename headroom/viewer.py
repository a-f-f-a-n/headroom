"""Offline trace comparison. Keep legacy scheduler and client clocks separate."""

import json
from html import escape

from headroom.engine.vllm_runner import _normalize_vllm_req_id
from headroom.metrics.collector import is_slo_met, load_records_jsonl, timing_checks

HEADER = """<!doctype html><meta charset=utf-8><title>Headroom • trace comparison</title>
<style>
body{font:15px system-ui;background:#f5f7fb;color:#172842;margin:3vw}h1{letter-spacing:-1px}
header{position:sticky;top:0;background:#f5f7fb;padding:12px;z-index:1}
details,section{background:white;padding:10px 16px;margin:4px;border-radius:8px}
summary{cursor:pointer;display:grid;align-items:center;grid-template-columns: minmax(155px,24%) 1fr 100px;gap:10px}
svg{width:100%;display:block}input{padding:8px}small{color:#526483}b{color:#b54234}
</style><h1>Headroom / request timelines</h1>
<header><input type=search placeholder="Filter by request ID" oninput="filterRows()">
<label><input type=checkbox onchange="filterRows()"> Misses only</label>
<p>Waiting ▪ gray · Prefill interval ▪ blue · Reasoning ▪ purple · Answer ▪ teal · Unknown ▪ sand · Preemption ▪ red · Deadlines ▪ black</p>
<small>Select a row for timing, events and deadline detail. Durations include any stalls. KV height ranges from 0 to 100%.</small></header>
<script>function filterRows(){const [q,m]=document.querySelectorAll('input');for(const row of document.querySelectorAll('details'))row.hidden=!row.dataset.id.includes(q.value)||(m.checked&&row.dataset.status!='miss')}</script>"""


def load(directory):
    summary = json.loads((directory / "summary.json").read_text())
    records = load_records_jsonl(directory / "records.jsonl")
    path = directory / "trace.jsonl"
    events = (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if path.exists()
        else []
    )
    origin = summary.get("monotonic_origin_s")
    for e in events:
        if "monotonic_s" in e and origin is not None:
            e["time_s"] = e["monotonic_s"] - origin
    return records, events, origin is not None


def timeline(r, events, aligned, end):
    legacy = not aligned
    schedule = None if legacy else r.first_scheduled_time_s
    answer = r.first_answer_token_time_s if r.ttfat_s is not None else None
    token = r.first_token_time_s
    stop = r.completion_time_s or end
    segments = [
        (
            r.arrival_time_s,
            schedule if schedule is not None else token or stop,
            "#dec7a2" if schedule is None else "#b7c4d4",
            "queue or unknown start",
        ),
        (schedule, token, "#417ac3", "prefill interval"),
        (token, answer or stop, "#9361b8" if r.reasoning_tokens else "#dec7a2", "before answer"),
        (answer, stop, "#168473", "answer"),
    ]
    svg = ['<svg viewBox="0 0 1000 28" role="img">']
    for start, finish, color, label in segments:
        if start is not None and finish is not None and finish > start:
            svg.append(
                f'<rect x="{1000 * start / end}" y="5" width="{1000 * (finish - start) / end}" height="18" fill="{color}"><title>{label} {start:.4f}–{finish:.4f}s</title></rect>'
            )
    deadlines = {"TTFT": r.ttft_slo_s, "TTFAT": r.ttfat_slo_s, "E2E": r.e2e_slo_s}
    for name, limit in deadlines.items():
        if limit is not None:
            svg.append(
                f'<rect x="{1000 * (r.arrival_time_s + limit) / end}" width="2" height="28"><title>{name} +{limit}s</title></rect>'
            )
    notes = []
    for e in events:
        if _normalize_vllm_req_id(str(e.get("request_id", ""))) != r.request_id:
            continue
        t = e.get("time_s")
        if t is None:
            continue
        notes.append(
            f"{e['event']} at {t:.4f}s · {e.get('policy', '')} · {e.get('reason', '')} · freed blocks {e.get('freed_blocks', '—')}"
        )
        if aligned and e["event"] == "preempt":
            svg.append(f'<rect x="{1000 * t / end}" width="5" height="28" fill="#e43c34"/>')
    status = "unknown" if legacy else ("pass" if is_slo_met(r) else "miss")
    rid = escape(r.request_id)
    info = dict(
        arrival=r.arrival_time_s,
        submitted=r.metadata.get("submitted_s"),
        admitted=r.metadata.get("engine_admitted_s"),
        scheduled=schedule,
        first_output=token,
        first_answer=answer,
        end=r.completion_time_s,
        finish=r.metadata.get("finish_reason", r.status),
        timing=timing_checks(r),
        TPOT_limit=r.tpot_slo_s,
        events=notes,
    )
    return f"""<details data-id="{rid}" data-status="{status}"><summary><span>{rid}<br><small>{escape(r.workload_class)}</small></span>{"".join(svg)}</svg><strong>{status}</strong></summary><pre>{escape(json.dumps(info, indent=2))}</pre></details>"""


def visualize(args):
    runs = [load(p) for p in args.directories]
    end = max(
        [0.001]
        + [
            max(
                r.completion_time_s or 0,
                r.arrival_time_s + max(r.e2e_slo_s, r.ttft_slo_s, r.ttfat_slo_s or 0),
            )
            for rows, _, _ in runs
            for r in rows
        ]
    )
    page = [HEADER, f"<p>Shared client axis · 0 to {end:.2f} seconds</p>"]
    for directory, (rows, events, aligned) in zip(args.directories, runs, strict=True):
        page.append(f"<h2>{escape(str(directory))}</h2>")
        if not aligned:
            page.append(
                "<b>Legacy run · answer completion unknown. Event times are relative to scheduler start. KV chart has an independent axis.</b>"
            )
        kv = [
            (e["time_s"], e["kv_usage"])
            for e in events
            if e.get("event") == "step" and "kv_usage" in e and e.get("time_s", 0) >= 0
        ]
        if kv:
            limit = end if aligned else max(0.001, kv[-1][0])
            points = " ".join(f"{1000 * t / limit:.2f},{60 * (1 - u):.2f}" for t, u in kv)
            page.append(
                f'<section>KV samples · 0–{limit:.2f}s<svg viewBox="0 0 1000 60"><polyline points="{points}" stroke="#24628c" fill="none" /></svg></section>'
            )
        changes = []
        for event in events:
            policy = event.get("policy")
            if policy and (not changes or changes[-1][0] != policy):
                changes.append((policy, event.get("time_s", 0)))
        if changes:
            page.append(
                "<section>Policy history · "
                + escape(" → ".join(f"{p} at {t:.3f}s" for p, t in changes))
                + "</section>"
            )
        page.extend(
            timeline(r, events, aligned, end) for r in sorted(rows, key=lambda r: r.arrival_time_s)
        )
    with args.output.open("x") as f:
        f.write("\n".join(page))
    print(args.output)
