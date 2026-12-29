from dataclasses import dataclass

import pytest

from headroom.engine.vllm_runner import VLLMRunConfig, _build_engine_args_kwargs


@dataclass
class Args:
    scheduler_cls: str
    async_scheduling: bool


def test_overlap_requires_native_async_hooks():
    cfg = VLLMRunConfig(policy_label="headroom_adaptive_v2", async_scheduling=True)
    assert _build_engine_args_kwargs(cfg, Args) == {"async_scheduling": True}
    cfg.scheduler_cls = "headroom.engine.vllm_scheduler.HeadroomVLLMScheduler"
    with pytest.raises(ValueError, match="HeadroomAsyncScheduler"):
        _build_engine_args_kwargs(cfg, Args)
    cfg.scheduler_cls = "headroom.engine.async_scheduler.HeadroomAsyncScheduler"
    assert _build_engine_args_kwargs(cfg, Args)["scheduler_cls"] == cfg.scheduler_cls
    cfg.policy_label = "guarded_v4_online"
    with pytest.raises(ValueError, match="calibrated"):
        _build_engine_args_kwargs(cfg, Args)
    cfg.async_scheduling = False
    with pytest.raises(ValueError, match="async"):
        _build_engine_args_kwargs(cfg, Args)


def test_pending_turns_consume_credit_until_retired():
    from headroom.engine.inflight import InflightGuard

    g = InflightGuard()

    def budget(t):
        return g.limit(["int-0"], t, 2048, 0.35, [(1000, 400)])

    initial = budget(0)
    grants = {"int-0": 1, "lng-1": initial - 1}
    g.record(grants)
    g.dispatch(1, grants, 0)
    queued = budget(0.001)
    assert g.buffer_ms > 0 and g.margin_ms == 0
    g.dispatch(2, {"int-0": 1}, 0.001)
    assert g.pending[2] > g.pending[1]
    g.retire(1, 0.001)
    assert 2 in g.pending
    g.retire(2, 0.002)
    assert budget(0.002) > queued and not g.pending


def test_early_retirement_removes_forecast_drift():
    from headroom.engine.inflight import InflightGuard

    guard = InflightGuard()
    guard.limit(["int-0"], 0, 2048, 0.35)
    grant = {"int-0": 1}
    guard.dispatch(0, grant, 0)
    duration = guard.pending[0]
    for i in range(1, 201):
        now = i * 0.005
        guard.dispatch(i, grant, now)
        guard.retire(i - 1, now)
        assert guard.pending[i] - now == pytest.approx(duration)
    guard.retire(200, 1.02)
    assert not guard.pending
