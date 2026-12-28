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
    with pytest.raises(ValueError, match="unpaced"):
        _build_engine_args_kwargs(cfg, Args)
    cfg.async_scheduling = False
    with pytest.raises(ValueError, match="async"):
        _build_engine_args_kwargs(cfg, Args)
