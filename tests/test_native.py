from types import SimpleNamespace

import pytest

from headroom.schedulers import make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.simulator.native import allocate
from headroom.types import RequestSpec


def test_native_running_can_exhaust_shared_cap():
    prompt = SimpleNamespace(request_id="lng", num_prompt_tokens=256, num_computed_tokens=12)
    decoder = SimpleNamespace(request_id="int", num_prompt_tokens=30, num_computed_tokens=32)
    assert allocate([prompt, decoder], [], 64, 0).decode_ids == []
    plan = allocate([decoder, prompt], [], 64, 0)
    assert plan.decode_ids == ["int"] and plan.prefill_chunks == {"lng": 63}
    assert not allocate([decoder], [prompt], 1, 1).admit_ids


def test_prefix_cache_recency_and_size():
    specs = [
        RequestSpec(str(i), i, 32, 2, prefix_group_id=k, shared_prefix_tokens=16)
        for i, k in enumerate("ABACB")
    ]
    for capacity, expected in [(2, [0, 0, 16, 0, 0]), (3, [0, 0, 16, 0, 16]), (0, [0] * 5)]:
        cfg = SimulatorConfig(prefix_cache_blocks=capacity)
        records = DiscreteEventSimulator(cfg).run(specs, make_policy("fcfs")).records
        assert [r.cached_prefix_tokens for r in records] == expected


def test_native_dispatch_paid_once_and_optional_rejection():
    specs = [RequestSpec("int-0", 0, 32, 4, e2e_slo_s=0.00001)]
    cfg = SimulatorConfig(batch_construction="vllm_exact")

    def sim():
        return DiscreteEventSimulator(cfg).run(specs, make_policy("headroom_adaptive_v2"))

    baseline = sim()
    cfg.native_overhead_s = 0.001
    assert sim().total_time_s == pytest.approx(baseline.total_time_s + 0.004)
    cfg.reject_unrecoverable = True
    assert sim().records[0].error == "rejected_unrecoverable"
