import pytest

from headroom.engine.step_cost import t4_cost
from headroom.engine.vllm_scheduler import (
    CALIBRATED,
    HeadroomVLLMConfig,
    can_admit_request,
    guard_for,
)
from headroom.schedulers import make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.types import RequestSpec


def test_cost_table_inverse_is_maximal():
    model = t4_cost()
    for d in (1, 3, 9, 32):
        for k in (0, 0.3, 0.98):
            for ms in (-1, 30, 50, 125, 300, 900):
                n = model.budget(ms, d, k, 2048)
                assert 0 <= n <= 2048
                assert n == 0 or model.predict(n, d, k) <= ms
                assert n == 2048 or model.predict(n + 1, d, k) > ms


def test_dynamic_ceiling_and_feedback():
    guard = guard_for("guarded_v4_online")
    ids = ["int-0", "lng-1"]

    def step(t):
        return guard.limit(ids, t, 2048, 0.3, [(900, 500)])

    assert guard.limit([], 0, 2048, 0) == 2048
    first = step(0)
    assert first == 2 + t4_cost().budget(50, 2, 0.3, 900)
    guard.record({"int-0": 1, "lng-1": 1, "int-3": 30})
    assert step(0.110) == 2
    assert guard.margin_ms == pytest.approx(7)
    guard.record({"int-0": 1, "lng-1": 1})
    assert step(0.12) > 2
    guard.limit([], 2, 2048, 0)
    assert guard.margin_ms == 0
    assert guard.limit(ids, 3, 4, 0.3, [(500, 100)]) <= 4


def test_ignore_discontinuous_and_disabled_feedback():
    for name, key in [("guarded_v4_table", "int-1"), ("guarded_v4_online", "int-2")]:
        guard = guard_for(name)
        guard.limit(["int-1"], 0, 512, 0.1, [(100, 100)])
        guard.record({"int-1": 1, "new": 10})
        guard.limit([key], 0.2, 512, 0.1, [(100, 100)])
        assert guard.margin_ms == 0


def test_one_page_and_hybrid():
    def admit(name, free, running):
        return can_admit_request(
            3, free, 100, running, 0.1, HeadroomVLLMConfig(policy="guarded_v4_" + name)
        )

    assert admit("page", 7, 4) and not admit("page", 6, 4)
    assert admit("online", 6, 4) and not admit("hybrid", 6, 4)
    assert admit("hybrid", 0, 0)


@pytest.mark.parametrize("name", CALIBRATED)
def test_native_calibrated_progress(name):
    cfg = SimulatorConfig(batch_construction="vllm_exact", max_num_batched_tokens=64)
    specs = [RequestSpec(f"int-{i}", i * 0.01, 128, 10) for i in range(6)]
    result = DiscreteEventSimulator(cfg).run(specs, make_policy(name))
    assert len(result.records) == 6 and result.skipped_decodes == 0
    assert all(r.output_tokens == 10 for r in result.records)
