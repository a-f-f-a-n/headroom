"""Tests for M10–M11 diverse prompts, regime shifts, roofline sim invariants, and length predictor."""

from __future__ import annotations

import json
from pathlib import Path

from headroom.schedulers import make_policy
from headroom.schedulers.predictor import (
    RidgeOutputLengthPredictor,
    cross_validate_ridge,
    extract_prompt_features,
    load_deduplicated_real_traces,
)
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.types import RequestRecord
from headroom.workloads.diverse_prompts import (
    build_diverse_memory_constrained_prompts,
    build_natural_4b_pressure_prompts,
    build_regime_shift_prompts,
)
from headroom.workloads.generator import WorkloadConfig, generate_workload


def test_diverse_prompts_have_zero_64_word_prefix_overlap() -> None:
    prompts = build_diverse_memory_constrained_prompts(num_prompts=28, arrival_rate_rps=1.8, seed=42)
    assert len(prompts) == 28
    # Verify distinct opening 32-word prefixes across ALL requests (well under a 64-token block).
    openings = [" ".join(p["prompt"].split()[:32]) for p in prompts]
    assert len(openings) == len(set(openings))
    # Verify prompt features exist and are non-negative.
    for p in prompts:
        pf = p["prompt_features"]
        assert pf["word_count"] > 0
        assert pf["digit_count"] >= 0


def test_regime_shift_and_4b_prompts_deterministic() -> None:
    p1 = build_regime_shift_prompts(num_prompts=36, seed=42)
    p2 = build_regime_shift_prompts(num_prompts=36, seed=42)
    assert p1 == p2
    assert [p["regime_phase"] for p in p1].count(1) == 12
    assert [p["regime_phase"] for p in p1].count(2) == 12
    assert [p["regime_phase"] for p in p1].count(3) == 12
    assert all(p["workload_class"] == "interactive" for p in p1[:12])

    p4b = build_natural_4b_pressure_prompts(num_prompts=24, arrival_rate_rps=1.4, seed=42)
    assert len(p4b) == 24
    lng_words = [p["prompt_features"]["word_count"] for p in p4b if p["workload_class"] == "long_context"]
    assert lng_words and min(lng_words) >= 900

    # Simulator regime_shift workload determinism
    w1 = generate_workload(WorkloadConfig(category="regime_shift", num_requests=36, seed=7))
    w2 = generate_workload(WorkloadConfig(category="regime_shift", num_requests=36, seed=7))
    assert [(r.request_id, r.arrival_time_s, r.metadata.get("regime_phase")) for r in w1] == [
        (r.request_id, r.arrival_time_s, r.metadata.get("regime_phase")) for r in w2
    ]


def test_roofline_simulator_and_v2_invariants() -> None:
    cfg = SimulatorConfig(
        name="roofline_test",
        batch_model="roofline",
        total_kv_blocks=64,
        block_size_tokens=32,
        step_overhead_s=0.0015,
        weight_read_ms=9.0,
        decode_marginal_ms_per_token=0.25,
        attn_ms_per_1k_kv_tokens=0.45,
        prefill_ms_per_token=0.25,
    )
    specs = generate_workload(WorkloadConfig(category="regime_shift", num_requests=30, seed=42))
    pol = make_policy("headroom_adaptive_v2")
    res = DiscreteEventSimulator(cfg).run(specs, pol)
    assert len(res.records) == 30
    assert all(r.status == "completed" for r in res.records)
    assert res.peak_kv_occupancy <= 1.0 + 1e-9
    # Online EWMA should have adapted from default 60 tok/s.
    assert pol.ewma_decode_tok_s != 60.0
    assert 5.0 <= pol.ewma_decode_tok_s <= 250.0


def test_ridge_predictor_deduplication_and_cv(tmp_path: Path) -> None:
    # Create two policy dirs with identical (model, mode, seed, request_id) to verify deduplication.
    for pol in ("fcfs", "nested_wait"):
        d = tmp_path / pol
        d.mkdir(parents=True)
        (d / "summary.json").write_text(
            json.dumps({"config": {"model": "Qwen/Qwen3-0.6B", "workload_mode": "memory_constrained", "seed": 42}}),
            encoding="utf-8",
        )
        from headroom.metrics.collector import save_records_jsonl

        recs = []
        for i in range(15):
            wc = "interactive" if i < 5 else ("reasoning" if i < 10 else "long_context")
            out = 50 + i if wc == "interactive" else (420 + 10 * i if wc == "reasoning" else 200 + 5 * i)
            recs.append(
                RequestRecord(
                    request_id=f"{wc[:3]}-{i:04d}",
                    workload_class=wc,
                    arrival_time_s=float(i),
                    prompt_tokens=64 if wc == "interactive" else (128 if wc == "reasoning" else 600),
                    cached_prefix_tokens=0,
                    output_tokens=out,
                    reasoning_tokens=300 if wc == "reasoning" else 0,
                    first_scheduled_time_s=float(i) + 0.05,
                    first_token_time_s=float(i) + 0.08,
                    first_answer_token_time_s=float(i) + 0.10,
                    completion_time_s=float(i) + 2.0,
                    status="completed",
                    is_simulated=False,
                    policy_name=pol,
                    metadata={"enable_thinking": wc == "reasoning"},
                )
            )
        save_records_jsonl(recs, d / "records.jsonl")

    dedup = load_deduplicated_real_traces([tmp_path])
    assert len(dedup) == 15  # 30 records deduplicated to 15 unique prompts!

    model, report = cross_validate_ridge(dedup, n_folds=3, alpha=0.5, seed=42)
    assert isinstance(model, RidgeOutputLengthPredictor)
    assert report.num_samples == 15
    assert report.spearman_rho > 0.8
    assert report.mean_pred_latency_us < 1000.0  # sub-millisecond inference
    pred = model.predict_one(extract_prompt_features(64, "interactive", False))
    assert 20.0 <= pred <= 120.0
