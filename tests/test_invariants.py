"""Core simulator and scheduler invariant tests."""

from __future__ import annotations

import pytest

from headroom.schedulers import POLICY_REGISTRY, make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.types import RequestSpec, WorkloadClass
from headroom.workloads.generator import WorkloadConfig, generate_workload


@pytest.mark.parametrize("policy_name", sorted(POLICY_REGISTRY.keys()))
def test_no_requests_lost_and_unique_completion(policy_name: str) -> None:
    reqs = generate_workload(
        WorkloadConfig(category="heterogeneous", num_requests=30, arrival_rate_rps=4.0, seed=7)
    )
    sim = DiscreteEventSimulator(
        SimulatorConfig(total_kv_blocks=256, max_num_seqs=16, max_num_batched_tokens=512)
    )
    res = sim.run(reqs, make_policy(policy_name))

    assert len(res.records) == len(reqs)
    ids = [r.request_id for r in res.records]
    assert len(set(ids)) == len(reqs)
    assert all(r.status == "completed" for r in res.records)
    assert all(r.is_simulated for r in res.records)
    assert all(r.completion_time_s is not None and r.completion_time_s >= r.arrival_time_s for r in res.records)


@pytest.mark.parametrize("policy_name", sorted(POLICY_REGISTRY.keys()))
def test_preemption_resumes_under_tight_memory(policy_name: str) -> None:
    reqs = generate_workload(
        WorkloadConfig(category="memory_constrained", num_requests=12, arrival_rate_rps=3.0, seed=11)
    )
    sim = DiscreteEventSimulator(
        SimulatorConfig(total_kv_blocks=160, max_num_seqs=12, max_num_batched_tokens=512)
    )
    res = sim.run(reqs, make_policy(policy_name))

    assert len(res.records) == len(reqs)
    # Every request either completes or cleanly reports a known capacity/thrash error.
    for r in res.records:
        if r.status == "failed":
            assert r.error in ("kv_capacity_exceeded", "preemption_thrash_limit")
        else:
            assert r.status == "completed"
    assert res.peak_kv_occupancy <= 1.0 + 1e-6


def test_empty_workload() -> None:
    sim = DiscreteEventSimulator()
    res = sim.run([], make_policy("fcfs"))
    assert res.records == []
    assert res.num_iterations == 0
    assert res.total_time_s == 0.0


def test_oversized_request_fails_cleanly() -> None:
    req = RequestSpec(
        request_id="too-big",
        arrival_time_s=0.0,
        prompt_tokens=2048,
        target_output_tokens=64,
        workload_class=WorkloadClass.LONG_CONTEXT,
    )
    sim = DiscreteEventSimulator(SimulatorConfig(total_kv_blocks=32, block_size_tokens=16))
    res = sim.run([req], make_policy("fcfs"))
    assert len(res.records) == 1
    assert res.records[0].status == "failed"
    assert res.records[0].error == "kv_capacity_exceeded"


def test_non_oracle_policies_never_see_future_lengths() -> None:
    seen_oracle_values: list[int | None] = []

    from headroom.schedulers.baselines import FCFSPolicy

    class SpyFCFS(FCFSPolicy):
        def order_waiting(self, candidates, state):
            for c in candidates:
                seen_oracle_values.append(c.oracle_target_output_tokens)
                seen_oracle_values.append(c.oracle_reasoning_tokens)
            return super().order_waiting(candidates, state)

    reqs = generate_workload(WorkloadConfig(category="reasoning", num_requests=5, seed=3))
    sim = DiscreteEventSimulator(SimulatorConfig(total_kv_blocks=256))
    sim.run(reqs, SpyFCFS())
    assert seen_oracle_values
    assert all(v is None for v in seen_oracle_values)


def test_optional_queue_samples_leave_service_unchanged():
    requests = generate_workload(
        WorkloadConfig(category="heterogeneous", num_requests=12, arrival_rate_rps=4, seed=7)
    )
    sim = DiscreteEventSimulator(SimulatorConfig())
    default = sim.run(requests, make_policy("fcfs"))
    sampled = sim.run(requests, make_policy("fcfs"), collect_queue_depth=True)
    assert not default.queue_depth_timeline
    assert sampled.queue_depth_timeline
    assert [t for t, _ in sampled.queue_depth_timeline] == [
        t for t, _ in sampled.kv_occupancy_timeline
    ]
    assert default.records == sampled.records
