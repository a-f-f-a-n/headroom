from benchmarks.simulation.v4_tail import Probe, TrialPolicy, aggregate
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.types import RequestSpec


def test_mixed_recovery_and_idle_limits():
    guard = Probe("credit", 640)

    def limit(t, ceiling=2048):
        return guard.limit(["x"], t, ceiling, 0.1, [(960, 2500)], {"x": 50})

    assert limit(0, 256) == 256
    guard.record({"x": 1, "p": 255})
    assert limit(0.089) == 1
    guard.record({"x": 1})
    assert limit(0.100) == 641
    assert guard.limit([], 0.101, 2048, 0.1, [(900, 500)], {}) == 2048


def test_urgent_scheduler_keeps_deadline_for_scoring():
    spec = RequestSpec("doc", 0, 850, 10, ttft_slo_s=2.5)
    result = DiscreteEventSimulator(SimulatorConfig()).run([spec], TrialPolicy("early", 0))
    assert result.records[0].ttft_slo_s == 2.5


def test_gate_is_strict_and_uses_all_requests():
    def test_row(delay, n):
        return dict(
            kind="credit", condition="nominal", cap=640, hits=n, n=100, p95=delay, max_gap=120
        )

    for ms, hits, passes in [(299, 99, 1), (300, 99, 0), (299, 98, 0)]:
        result = list(aggregate([(test_row(ms, hits), [ms] * 100)]))[0]
        assert result["passes"] == passes
