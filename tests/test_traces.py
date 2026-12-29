import pytest

from benchmarks.simulation.traces import azure
from headroom.engine.vllm_runner import VLLMRunConfig, _build_prompts


def test_windows():
    ids = set()
    for window in range(10):
        rows = azure(window, 3)
        assert rows[-1].arrival_time_s == pytest.approx(59 / 3)
        ids.update(r.request_id for r in rows)
    assert len(ids) == 600
    with pytest.raises(ValueError):
        azure(10)


def test_paired_inputs():
    cfg = VLLMRunConfig(seed=901)
    before = _build_prompts(cfg)
    cfg.policy_label = "nested_wait"
    assert before == _build_prompts(cfg)


def test_preemption_preserves_emitted_tokens():
    from headroom.schedulers import make_policy
    from headroom.simulator.config import SimulatorConfig
    from headroom.simulator.engine import DiscreteEventSimulator

    sim = DiscreteEventSimulator(SimulatorConfig(total_kv_blocks=96, block_size_tokens=64))
    run = sim.run(azure(0, 4), make_policy("fcfs"))
    assert run.preemption_events
    for row in run.records:
        assert len(row.token_timestamps_s) == row.output_tokens
        if row.output_tokens:
            assert row.first_token_time_s == row.token_timestamps_s[0]
