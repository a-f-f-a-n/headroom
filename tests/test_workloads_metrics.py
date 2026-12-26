"""Unit tests for workload determinism, metrics computation, and simulator calibration."""

from __future__ import annotations

import pytest

from headroom.metrics.collector import compute_metrics, jain_fairness_index
from headroom.simulator.calibration import fit_cost_model_from_records
from headroom.simulator.config import SimulatorConfig
from headroom.types import RequestRecord
from headroom.workloads.generator import WORKLOAD_CATEGORIES, WorkloadConfig, generate_workload


@pytest.mark.parametrize("category", WORKLOAD_CATEGORIES)
def test_workload_determinism(category: str) -> None:
    cfg = WorkloadConfig(category=category, num_requests=25, seed=123)
    a = generate_workload(cfg)
    b = generate_workload(cfg)
    assert len(a) == 25
    assert [r.prompt_tokens for r in a] == [r.prompt_tokens for r in b]
    assert [r.target_output_tokens for r in a] == [r.target_output_tokens for r in b]
    assert [r.arrival_time_s for r in a] == [r.arrival_time_s for r in b]
    # Sorted by arrival time
    times = [r.arrival_time_s for r in a]
    assert times == sorted(times)


def test_jain_fairness_bounds() -> None:
    assert jain_fairness_index([1.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert jain_fairness_index([1.0, 0.0]) == pytest.approx(0.5)
    assert jain_fairness_index([]) == pytest.approx(1.0)


def test_metrics_computation_and_calibration() -> None:
    # Synthetic linear data: ttft = 0.01 + 0.0001 * prompt, decode = 0.01 * (out - 1)
    records = []
    for i, (p, o) in enumerate([(100, 21), (200, 41), (400, 61), (800, 101)]):
        ttft = 0.01 + 0.0001 * p
        e2e = ttft + 0.01 * (o - 1)
        records.append(
            RequestRecord(
                request_id=f"r-{i}",
                workload_class="interactive",
                arrival_time_s=0.0,
                prompt_tokens=p,
                cached_prefix_tokens=0,
                output_tokens=o,
                reasoning_tokens=0,
                first_scheduled_time_s=0.005,
                first_token_time_s=ttft,
                first_answer_token_time_s=ttft,
                completion_time_s=e2e,
                token_timestamps_s=[ttft + 0.01 * k for k in range(o)],
                is_simulated=False,
                policy_name="test",
                metadata={"finish_reason": "stop"},
            )
        )

    m = compute_metrics(records, policy_name="test", workload="unit", is_simulated=False)
    assert m.num_completed == 4
    assert m.slo_attainment_rate == 1.0
    assert m.tpot_mean_s == pytest.approx(0.01, abs=1e-4)

    cal = fit_cost_model_from_records(records, SimulatorConfig())
    assert cal.config.calibrated is True
    assert cal.fitted_step_overhead_s == pytest.approx(0.01, abs=1e-3)
    assert cal.fitted_prefill_ms_per_token == pytest.approx(0.1, abs=1e-2)
    assert cal.fitted_decode_ms_per_token == pytest.approx(10.0, abs=0.1)
