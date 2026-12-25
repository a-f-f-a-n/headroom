"""Diagnostic CLI for analyzing Headroom real-GPU or simulated traces."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from headroom.metrics.collector import is_slo_met, load_records_jsonl


def _read_trace_events(trace_path: Path | None) -> list[dict[str, Any]]:
    if trace_path is None or not trace_path.exists():
        return []
    events: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def diagnose_run(run_dir: str | Path) -> dict[str, Any]:
    """Produce structured diagnostics for a single run directory."""
    rdir = Path(run_dir)
    records_path = rdir / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"Missing {records_path}")
    records = load_records_jsonl(records_path)
    trace_events = _read_trace_events(rdir / "trace.jsonl")

    completed = [r for r in records if r.status == "completed"]
    worst_e2e = sorted(
        completed,
        key=lambda r: r.e2e_latency_s or 0.0,
        reverse=True,
    )[:5]
    worst_ttft = sorted(
        completed,
        key=lambda r: r.ttft_s or 0.0,
        reverse=True,
    )[:5]

    def _decompose(r) -> dict[str, Any]:
        ttft = r.ttft_s or 0.0
        ttfat = r.ttfat_s if r.ttfat_s is not None else ttft
        e2e = r.e2e_latency_s or 0.0
        reasoning_s = max(0.0, ttfat - ttft)
        decode_s = max(0.0, e2e - ttfat)
        return {
            "request_id": r.request_id,
            "workload_class": r.workload_class,
            "prompt_tokens": r.prompt_tokens,
            "output_tokens": r.output_tokens,
            "reasoning_tokens": r.reasoning_tokens,
            "queue_wait_s": round(r.queue_wait_s or 0.0, 4),
            "ttft_s": round(ttft, 4),
            "reasoning_s": round(reasoning_s, 4),
            "decode_s": round(decode_s, 4),
            "e2e_s": round(e2e, 4),
            "e2e_slo_s": r.e2e_slo_s,
            "slo_met": is_slo_met(r),
            "num_preemptions": r.num_preemptions,
            "recomputed_tokens": r.recomputed_tokens,
        }

    # Preemption storm windows (bucket into 2-second windows)
    preempts = [e for e in trace_events if e.get("event") == "preempt"]
    steps = [e for e in trace_events if e.get("event") == "step"]
    storm_buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ev in preempts:
        t = float(ev.get("time_s", 0.0))
        storm_buckets[int(t // 2.0)].append(ev)

    storms: list[dict[str, Any]] = []
    for bucket, evs in sorted(storm_buckets.items(), key=lambda kv: -len(kv[1]))[:5]:
        class_counts: Counter[str] = Counter()
        for ev in evs:
            rid = str(ev.get("request_id", ""))
            if rid.startswith("warmup-"):
                continue
            if rid.startswith("int-"):
                class_counts["interactive"] += 1
            elif rid.startswith("rea-"):
                class_counts["reasoning"] += 1
            elif rid.startswith("lng-"):
                class_counts["long_context"] += 1
            elif rid.startswith("pfx-"):
                class_counts["shared_prefix"] += 1
            else:
                class_counts["other"] += 1
        win_steps = [
            float(s.get("kv_usage", 0.0))
            for s in steps
            if bucket * 2.0 <= float(s.get("time_s", 0.0)) < (bucket + 1) * 2.0
        ]
        storms.append(
            {
                "window_start_s": round(bucket * 2.0, 2),
                "window_end_s": round((bucket + 1) * 2.0, 2),
                "num_preemptions": len(evs),
                "peak_kv_usage": round(max(win_steps), 4) if win_steps else None,
                "evicted_by_class": dict(class_counts),
            }
        )

    # Cross-class impact breakdown
    by_class: dict[str, list] = defaultdict(list)
    for r in records:
        by_class[r.workload_class].append(r)

    class_breakdown: dict[str, dict[str, Any]] = {}
    for cls, items in sorted(by_class.items()):
        comp = [x for x in items if x.status == "completed"]
        ttfts = [x.ttft_s for x in comp if x.ttft_s is not None]
        ttfats = [x.ttfat_s for x in comp if x.ttfat_s is not None]
        e2es = [x.e2e_latency_s for x in comp if x.e2e_latency_s is not None]
        class_breakdown[cls] = {
            "count": len(items),
            "completed": len(comp),
            "slo_attainment": round(sum(1 for x in comp if is_slo_met(x)) / max(1, len(items)), 4),
            "ttft_p95_s": round(float(np.percentile(ttfts, 95)), 4) if ttfts else 0.0,
            "ttfat_p95_s": round(float(np.percentile(ttfats, 95)), 4) if ttfats else 0.0,
            "e2e_p95_s": round(float(np.percentile(e2es, 95)), 4) if e2es else 0.0,
            "mean_output_tokens": round(float(np.mean([x.output_tokens for x in comp])), 2) if comp else 0.0,
            "preemptions": sum(x.num_preemptions for x in items),
        }

    return {
        "run_dir": str(rdir),
        "num_records": len(records),
        "num_completed": len(completed),
        "num_trace_steps": len(steps),
        "num_trace_preemptions": len(preempts),
        "worst_e2e": [_decompose(r) for r in worst_e2e],
        "worst_ttft": [_decompose(r) for r in worst_ttft],
        "preemption_storms": storms,
        "class_breakdown": class_breakdown,
    }


def audit_matrix_equivalence(matrix_dir: str | Path) -> dict[str, Any]:
    """Check mean output-length equivalence across policies within each workload/seed."""
    mdir = Path(matrix_dir)
    groups: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for summary_file in sorted(mdir.rglob("summary.json")):
        if summary_file.name == "matrix_summary.json":
            continue
        meta = json.loads(summary_file.read_text(encoding="utf-8"))
        cfg = meta.get("config", {})
        m = meta.get("metrics", {})
        key = f"{cfg.get('workload_mode')}_{Path(cfg.get('model', '')).name}_s{cfg.get('seed')}"
        pol = cfg.get("policy_label", m.get("policy_name", "unknown"))
        ncomp = max(1, int(m.get("num_completed", 0)))
        groups[key][pol] = {
            "mean_output_tokens": round(float(m.get("output_tokens_total", 0)) / ncomp, 2),
            "slo_attainment_rate": float(m.get("slo_attainment_rate", 0.0)),
            "output_tok_per_s": float(m.get("output_tok_per_s", 0.0)),
            "total_preemptions": int(m.get("total_preemptions", 0)),
        }

    audits: dict[str, Any] = {}
    for key, pols in sorted(groups.items()):
        lens = [v["mean_output_tokens"] for v in pols.values()]
        mean_len = float(np.mean(lens)) if lens else 0.0
        max_rel_diff = (max(lens) - min(lens)) / max(1.0, mean_len) if len(lens) >= 2 else 0.0
        audits[key] = {
            "policies": pols,
            "max_output_len_rel_diff": round(max_rel_diff, 4),
            "equivalent_outputs": max_rel_diff <= 0.05,
        }
    return audits


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose Headroom request and scheduler traces.")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--matrix-dir", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    if not args.run_dir and not args.matrix_dir:
        raise SystemExit("Provide --run-dir or --matrix-dir")

    output: dict[str, Any] = {}
    if args.run_dir:
        diag = diagnose_run(args.run_dir)
        output["run_diagnostics"] = diag
        print(f"=== Run Diagnostics: {diag['run_dir']} ===")
        print(f"Records: {diag['num_completed']}/{diag['num_records']} completed | Trace steps: {diag['num_trace_steps']} | Preemptions: {diag['num_trace_preemptions']}")
        print("\nTop 5 Worst E2E Requests:")
        for row in diag["worst_e2e"]:
            print(
                f"  {row['request_id']:<10} ({row['workload_class']:<13}) e2e={row['e2e_s']:.3f}s "
                f"ttft={row['ttft_s']:.3f}s rea={row['reasoning_s']:.3f}s dec={row['decode_s']:.3f}s "
                f"preempts={row['num_preemptions']} slo_met={row['slo_met']}"
            )
        if diag["preemption_storms"]:
            print("\nTop Preemption Storm Windows:")
            for st in diag["preemption_storms"]:
                print(
                    f"  [{st['window_start_s']:.1f}s - {st['window_end_s']:.1f}s] "
                    f"preempts={st['num_preemptions']} peak_kv={st['peak_kv_usage']} evicted={st['evicted_by_class']}"
                )
        print("\nClass Breakdown:")
        for cls, info in diag["class_breakdown"].items():
            print(
                f"  {cls:<14} n={info['count']:<3} slo={info['slo_attainment']*100:5.1f}% "
                f"ttft_p95={info['ttft_p95_s']:.3f}s ttfat_p95={info['ttfat_p95_s']:.3f}s "
                f"e2e_p95={info['e2e_p95_s']:.3f}s out_mean={info['mean_output_tokens']:.1f} preempts={info['preemptions']}"
            )

    if args.matrix_dir:
        audit = audit_matrix_equivalence(args.matrix_dir)
        output["matrix_audit"] = audit
        print(f"\n=== Matrix Equivalence Audit: {args.matrix_dir} ===")
        for key, info in audit.items():
            print(f"  {key}: max_out_len_diff={info['max_output_len_rel_diff']*100:.2f}% equivalent={info['equivalent_outputs']}")

        # Run diagnostics on every run in the matrix too
        mdir = Path(args.matrix_dir)
        per_run = {}
        for sf in sorted(mdir.rglob("summary.json")):
            if sf.name == "matrix_summary.json":
                continue
            if (sf.parent / "records.jsonl").exists():
                rel = str(sf.parent.relative_to(mdir))
                per_run[rel] = diagnose_run(sf.parent)
        output["runs"] = per_run

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"\nWrote diagnostics to {p}")


if __name__ == "__main__":
    main()
