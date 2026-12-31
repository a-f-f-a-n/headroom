"""Optional vLLM 0.35.0 overlap experiment. Import only in an engine worker."""

import json
import os
import time
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from headroom.engine.inflight import InflightGuard
from headroom.engine.vllm_scheduler import HeadroomVLLMConfig, HeadroomVLLMScheduler


class HeadroomAsyncScheduler(HeadroomVLLMScheduler, AsyncScheduler):
    """Keep Headroom's admission wrapper and vLLM's native in-flight bookkeeping.

    Cooperative super() places AsyncScheduler before the common Scheduler base.
    Synchronous pacing models cannot infer completed work from async dispatches.
    """

    def __init__(self, *args, **kwargs):
        if HeadroomVLLMConfig.from_env().policy not in (
            "fcfs_instrumented",
            "guarded_v4_table",
            "headroom_adaptive_v2",
        ):
            raise ValueError("Unsupported async scheduler")
        super().__init__(*args, **kwargs)

    @staticmethod
    def _make_guard(policy):
        if policy == "guarded_v4_table":
            variant = os.getenv("HEADROOM_V4_PHASE")
            if variant:
                from headroom.engine.phase_guard import PhaseGuard

                return PhaseGuard(
                    json.loads(Path(os.environ["HEADROOM_STEP_PROFILE"]).read_text()), variant
                )
            return InflightGuard()
        return HeadroomVLLMScheduler._make_guard(policy)

    def schedule(self, throttle_prefills=False):
        output = super().schedule(throttle_prefills=throttle_prefills)
        if isinstance(self._hr_guard, InflightGuard):
            self._hr_guard.dispatch(id(output), output.num_scheduled_tokens, time.monotonic())
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if isinstance(self._hr_guard, InflightGuard):
            info = self._hr_guard.retire(id(scheduler_output), time.monotonic())
            if info:
                self._hr_trace.log("completion", **info)
        return super().update_from_output(scheduler_output, model_runner_output)
