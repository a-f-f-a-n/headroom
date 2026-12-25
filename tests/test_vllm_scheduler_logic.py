"""CPU unit tests for Headroom's pure-Python vLLM scheduler decision core."""

from __future__ import annotations

import json
from pathlib import Path

from headroom.engine.vllm_runner import (
    VLLMRunConfig,
    _build_prompts,
    _ingest_trace,
    _normalize_vllm_req_id,
)
from headroom.engine.vllm_scheduler import (
    HeadroomVLLMConfig,
    can_admit_request,
    dynamic_reserve_blocks,
    infer_class_and_slo,
    score_waiting_request,
    select_victim_index,
    should_defer_admission,
)


def test_infer_class_and_slo() -> None:
    assert infer_class_and_slo("int-0001") == ("interactive", 5.0)
    assert infer_class_and_slo("rea-0002") == ("reasoning", 28.0)
    assert infer_class_and_slo("pfx-0003") == ("shared_prefix", 7.0)
    assert infer_class_and_slo("lng-0004") == ("long_context", 22.0)
    assert infer_class_and_slo("other-99") == ("interactive", 10.0)


def test_dynamic_reserve_and_deadlock_safeguard() -> None:
    cfg = HeadroomVLLMConfig(policy="headroom_adaptive", base_reserve_frac=0.08, max_reserve_frac=0.20)
    assert dynamic_reserve_blocks(100, 0.30, cfg) == 0
    assert dynamic_reserve_blocks(100, 0.50, cfg) == 0
    assert 0 < dynamic_reserve_blocks(100, 0.65, cfg) < 8
    assert dynamic_reserve_blocks(100, 0.85, cfg) == 20

    # Progress safeguard: never defer if nothing is running.
    assert should_defer_admission(free_blocks=0, total_blocks=100, num_running=0, kv_usage=0.95, cfg=cfg) is False
    # Defer when running > 0 and free blocks <= reserve.
    assert should_defer_admission(free_blocks=15, total_blocks=100, num_running=4, kv_usage=0.85, cfg=cfg) is True
    assert should_defer_admission(free_blocks=25, total_blocks=100, num_running=4, kv_usage=0.85, cfg=cfg) is False

    # Per-request admission allows small prompts while parking oversized prompts.
    assert can_admit_request(prompt_blocks=2, free_blocks=25, total_blocks=100, num_running=4, kv_usage=0.85, cfg=cfg) is True
    assert can_admit_request(prompt_blocks=12, free_blocks=25, total_blocks=100, num_running=4, kv_usage=0.85, cfg=cfg) is False
    assert can_admit_request(prompt_blocks=12, free_blocks=25, total_blocks=100, num_running=0, kv_usage=0.85, cfg=cfg) is True

    # fcfs_instrumented and pascal_phase keep zero reserve.
    for pol in ("fcfs_instrumented", "pascal_phase"):
        c = HeadroomVLLMConfig(policy=pol)
        assert dynamic_reserve_blocks(100, 0.95, c) == 0
        assert should_defer_admission(free_blocks=1, total_blocks=100, num_running=2, kv_usage=0.95, cfg=c) is False
        assert can_admit_request(prompt_blocks=50, free_blocks=1, total_blocks=100, num_running=2, kv_usage=0.95, cfg=c) is True


def test_score_waiting_request_ordering_and_aging() -> None:
    # Starvation aging tier overrides urgency for headroom_adaptive.
    cfg = HeadroomVLLMConfig(policy="headroom_adaptive", starvation_threshold_s=6.0)
    old_req = score_waiting_request("lng-0001", 0.0, 600, 0, 0, 0, False, 0.5, 10.0, cfg)
    fresh_int = score_waiting_request("int-0002", 9.8, 64, 0, 0, 0, False, 0.5, 10.0, cfg)
    assert old_req < fresh_int

    # Under no starvation, interactive short prefill beats unstarted long_context.
    k_int = score_waiting_request("int-0003", 9.9, 64, 0, 0, 0, False, 0.5, 10.0, cfg)
    k_lng = score_waiting_request("lng-0004", 9.8, 800, 0, 0, 0, False, 0.5, 10.0, cfg)
    assert k_int < k_lng

    # PASCAL places reasoning under cap ahead of answering.
    pcfg = HeadroomVLLMConfig(policy="pascal_phase", reasoning_demotion_tokens=512)
    k_rea = score_waiting_request("rea-0001", 2.0, 128, 0, 100, 228, True, 0.7, 5.0, pcfg)
    k_ans = score_waiting_request("rea-0002", 1.0, 128, 0, 200, 328, False, 0.7, 5.0, pcfg)
    k_dem = score_waiting_request("rea-0003", 0.5, 128, 0, 700, 828, True, 0.7, 5.0, pcfg)
    assert k_rea < k_ans
    assert k_rea < k_dem

    # NestedWAIT prefers smaller uncached prompt under high occupancy (>= 0.78).
    ncfg = HeadroomVLLMConfig(policy="nested_wait")
    n_small = score_waiting_request("int-0001", 2.0, 64, 0, 0, 0, False, 0.85, 5.0, ncfg)
    n_big = score_waiting_request("lng-0002", 1.0, 800, 0, 0, 0, False, 0.85, 5.0, ncfg)
    assert n_small < n_big


def test_select_victim_index_policies() -> None:
    running = [
        {
            "request_id": "rea-0001",
            "arrival_time": 0.0,
            "prompt_tokens": 128,
            "cached_tokens": 0,
            "num_output_tokens": 120,
            "num_preemptions": 0,
            "kv_blocks": 10,
            "in_reasoning": True,
        },
        {
            "request_id": "lng-0002",
            "arrival_time": 1.0,
            "prompt_tokens": 700,
            "cached_tokens": 0,
            "num_output_tokens": 20,
            "num_preemptions": 0,
            "kv_blocks": 20,
            "in_reasoning": False,
        },
        {
            "request_id": "int-0003",
            "arrival_time": 2.0,
            "prompt_tokens": 40,
            "cached_tokens": 0,
            "num_output_tokens": 15,
            "num_preemptions": 0,
            "kv_blocks": 2,
            "in_reasoning": False,
        },
    ]
    assert select_victim_index(running, 5.0, HeadroomVLLMConfig(policy="fcfs_instrumented")) == 2
    assert select_victim_index(running, 5.0, HeadroomVLLMConfig(policy="nested_wait")) == 1
    assert select_victim_index(running, 5.0, HeadroomVLLMConfig(policy="pascal_phase")) == 1
    # Exponential anti-thrash: if lng-0002 was already preempted 3 times, protect it.
    running_thrashed = [dict(r) for r in running]
    running_thrashed[1]["num_preemptions"] = 3
    running_thrashed[2]["kv_blocks"] = 6
    assert select_victim_index(running_thrashed, 5.0, HeadroomVLLMConfig(policy="headroom_adaptive")) != 1


def test_vllm_runner_workload_modes_and_trace_ingest(tmp_path: Path) -> None:
    assert _normalize_vllm_req_id("lng-0007-8ed32512") == "lng-0007"
    assert _normalize_vllm_req_id("warmup-0-a5d723c5") == "warmup-0"
    assert _normalize_vllm_req_id("int-0001") == "int-0001"

    for mode in ("calibration", "heterogeneous", "memory_constrained", "bursty", "shared_prefix", "low_load"):
        prompts = _build_prompts(VLLMRunConfig(workload_mode=mode, num_prompts=16, seed=42))
        assert len(prompts) >= 12
        if mode == "calibration":
            assert all(p["ignore_eos"] is True for p in prompts)
        if mode == "shared_prefix":
            assert all(p["request_id"].startswith("pfx-") for p in prompts)

    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text(
        "\n".join([
            json.dumps({"event": "step", "kv_usage": 0.99, "overhead_s": 0.005}),
            json.dumps({"event": "admit", "request_id": "warmup-0-deadbeef", "cached_tokens": 128}),
            json.dumps({"event": "preempt", "request_id": "warmup-1-deadbeef", "recomputed_tokens": 99}),
            json.dumps({"event": "admit", "request_id": "pfx-0001-1234abcd", "cached_tokens": 256}),
            json.dumps({"event": "step", "kv_usage": 0.4, "overhead_s": 0.001}),
            json.dumps({"event": "step", "kv_usage": 0.9, "overhead_s": 0.002}),
            json.dumps({"event": "preempt", "request_id": "lng-0002-8ed32512", "recomputed_tokens": 512}),
        ]),
        encoding="utf-8",
    )
    info = _ingest_trace(trace_file)
    assert info["has_trace"] is True
    assert info["peak_kv_occupancy"] == 0.9
    assert info["mean_kv_occupancy"] == 0.65
    assert info["num_trace_preemptions"] == 1
    assert info["per_request_preemptions"]["lng-0002"] == 1
    assert info["per_request_recomputed"]["lng-0002"] == 512
    assert info["per_request_cached"]["pfx-0001"] == 256
    assert "warmup-0" not in info["per_request_cached"]
