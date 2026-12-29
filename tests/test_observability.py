"""Unit tests for trace diagnostics and observability chart generation."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.plots.plot_observability import (
    generate_all_observability_charts,
    plot_kv_and_preemptions_timeline,
)
from headroom.metrics.collector import save_records_jsonl
from headroom.types import RequestRecord
from scripts.diagnose_trace import audit_matrix_equivalence, diagnose_run


def _make_sample_run(run_dir: Path, policy: str = "fcfs_instrumented", with_preempts: bool = True) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    recs = [
        RequestRecord(
            request_id="int-0000",
            workload_class="interactive",
            arrival_time_s=0.0,
            prompt_tokens=64,
            cached_prefix_tokens=0,
            output_tokens=40,
            reasoning_tokens=0,
            first_scheduled_time_s=0.02,
            first_token_time_s=0.08,
            first_answer_token_time_s=0.08,
            completion_time_s=0.8,
            num_preemptions=0,
            is_simulated=False,
            policy_name=policy,
        ),
        RequestRecord(
            request_id="rea-0001",
            workload_class="reasoning",
            arrival_time_s=0.2,
            prompt_tokens=128,
            cached_prefix_tokens=0,
            output_tokens=200,
            reasoning_tokens=140,
            first_scheduled_time_s=0.25,
            first_token_time_s=0.35,
            first_answer_token_time_s=2.0,
            completion_time_s=3.2,
            num_preemptions=1 if with_preempts else 0,
            recomputed_tokens=180 if with_preempts else 0,
            is_simulated=False,
            policy_name=policy,
        ),
    ]
    save_records_jsonl(recs, run_dir / "records.jsonl")
    summary = {
        "config": {
            "model": "Qwen/Qwen3-0.6B",
            "workload_mode": "memory_constrained",
            "policy_label": policy,
            "seed": 42,
        },
        "metrics": {
            "policy_name": policy,
            "num_completed": 2,
            "output_tokens_total": 240,
            "slo_attainment_rate": 1.0,
            "ttft_p50_s": 0.1,
            "ttft_p95_s": 0.15,
            "e2e_p50_s": 1.9,
            "slo_goodput_tok_per_s": 75.0,
            "output_tok_per_s": 75.0,
            "total_preemptions": 1 if with_preempts else 0,
            "class_jain_fairness": 1.0,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    events = [
        {"event": "step", "time_s": 0.1, "kv_usage": 0.5, "num_waiting": 0, "total_blocks": 80},
        {"event": "step", "time_s": 1.0, "kv_usage": 0.92, "num_waiting": 2, "total_blocks": 80},
    ]
    if with_preempts:
        events.append({"event": "preempt", "time_s": 1.1, "request_id": "rea-0001", "kv_usage": 0.95})
    (run_dir / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")


def test_diagnose_run_and_matrix_audit(tmp_path: Path) -> None:
    mdir = tmp_path / "matrix"
    _make_sample_run(mdir / "w1_fcfs", policy="fcfs_instrumented", with_preempts=True)
    _make_sample_run(mdir / "w1_hr", policy="headroom_adaptive", with_preempts=False)

    diag = diagnose_run(mdir / "w1_fcfs")
    assert diag["num_completed"] == 2
    assert diag["num_trace_preemptions"] == 1
    assert len(diag["preemption_storms"]) == 1
    assert "reasoning" in diag["class_breakdown"]

    diag_clean = diagnose_run(mdir / "w1_hr")
    assert diag_clean["num_trace_preemptions"] == 0
    assert diag_clean["preemption_storms"] == []

    audit = audit_matrix_equivalence(mdir)
    assert len(audit) == 1
    entry = next(iter(audit.values()))
    assert entry["equivalent_outputs"] is True

    # Negative case: diverging mean output lengths (>5%) must be flagged.
    div_dir = tmp_path / "matrix_div"
    _make_sample_run(div_dir / "w1_a", policy="fcfs_instrumented", with_preempts=False)
    _make_sample_run(div_dir / "w1_b", policy="headroom_adaptive", with_preempts=False)
    b_sum = div_dir / "w1_b" / "summary.json"
    b_meta = json.loads(b_sum.read_text(encoding="utf-8"))
    b_meta["metrics"]["output_tokens_total"] = 400
    b_sum.write_text(json.dumps(b_meta), encoding="utf-8")
    div_audit = audit_matrix_equivalence(div_dir)
    assert next(iter(div_audit.values()))["equivalent_outputs"] is False


def test_observability_charts_generation(tmp_path: Path) -> None:
    mdir = tmp_path / "matrix"
    _make_sample_run(mdir / "w1_fcfs", policy="fcfs_instrumented", with_preempts=True)
    _make_sample_run(mdir / "w1_hr", policy="headroom_adaptive", with_preempts=False)

    out_dir = tmp_path / "charts"
    saved = generate_all_observability_charts(
        matrix_dir=mdir,
        fidelity_json=tmp_path / "missing_fidelity.json",
        ablation_json=tmp_path / "missing_ablation.json",
        out_dir=out_dir,
    )
    assert len(saved) >= 3
    for p in saved:
        assert p.exists() and p.stat().st_size > 1000

    # Empty runs safely return None
    assert plot_kv_and_preemptions_timeline([], out_dir / "none.png") is None
