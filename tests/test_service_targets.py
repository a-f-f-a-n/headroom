import json
import runpy
import sys
from types import SimpleNamespace

import pytest

from headroom.engine.ordering import score_waiting_request
from headroom.engine.pacing import prompt_deadlines
from headroom.engine.policy_config import HeadroomVLLMConfig
from headroom.engine.service import INTERACTIVE, ServiceTargets
from headroom.engine.telemetry import OnlineEngineTelemetry


def request(rid, extra):
    return SimpleNamespace(
        request_id=rid,
        sampling_params=SimpleNamespace(extra_args=extra),
        arrival_time=1,
        num_output_tokens=0,
        num_prompt_tokens=256,
        num_computed_tokens=0,
    )


@pytest.mark.parametrize("value", [-1, 0, True, "0.05", float("nan"), float("inf")])
def test_invalid_deadlines(value):
    with pytest.raises(ValueError):
        ServiceTargets.from_item(dict(workload_class="interactive", tpot_slo_s=value))


def test_missing_metadata_and_misleading_ids():
    assert ServiceTargets.from_request(request("rea-123", None)) == INTERACTIVE
    with pytest.raises(ValueError):
        ServiceTargets.from_request(request("int-123", {"headroom": {"workload_class": "unknown"}}))
    explicit = ServiceTargets("long_context", 0.75, None, 0.037, 12)
    for key in ("int-123", "b8c5a76e", "rea-987-87654321"):
        req = request(key, json.loads(json.dumps(explicit.extra_args())))
        live = OnlineEngineTelemetry()
        live.targets[key] = ServiceTargets.from_request(req)
        assert live.targets[key] == explicit
        assert live.decode_targets_ms([key]) == {key: 37}
        assert list(prompt_deadlines([], [req], {}, 1.5, live)) == [(256, 250)]
        cfg = HeadroomVLLMConfig(policy="guarded_v4_table")
        for age, tier in [(4, 1), (7, 0)]:
            assert score_waiting_request(key, 0, 256, 0, 0, 0, False, 0, age, cfg, live)[0] == tier
        live.observe_completion(key, 400)
        assert live.class_output_ewma["long_context"] > 220


def test_engine_adapter_lifecycle(monkeypatch):
    class FakeScheduler:
        def __init__(self):
            self.cache_config = SimpleNamespace()
            self.kv_cache_manager = SimpleNamespace(usage=0)
            self.running = []
            self.waiting = []
            self.max_num_scheduled_tokens = 2048

        def add_request(self, request):
            self.key = request.request_id

        def schedule(self, throttle_prefills=False):
            return SimpleNamespace(finished_req_ids=[self.key])

    monkeypatch.setitem(
        sys.modules, "vllm.v1.core.sched.scheduler", SimpleNamespace(Scheduler=FakeScheduler)
    )
    monkeypatch.setenv("HEADROOM_VLLM_POLICY", "guarded_v4_table")
    monkeypatch.delenv("HEADROOM_VLLM_TRACE_PATH", raising=False)
    cls = runpy.run_path("headroom/engine/vllm_scheduler.py")["HeadroomVLLMScheduler"]
    scheduler = cls()
    key = "int-opaque"
    req = request(key, {"headroom": {"workload_class": "reasoning"}})
    req.output_token_ids = [25]
    scheduler.add_request(req)
    assert scheduler._hr_in_reasoning(req)
    scheduler.schedule()
    assert not scheduler._hr_telemetry.targets
    scheduler.add_request(request(key, None))
    assert not scheduler._hr_in_reasoning(req)
