"""Optional vLLM 0.35.0 overlap experiment. Import only in an engine worker."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from headroom.engine.vllm_scheduler import HeadroomVLLMConfig, HeadroomVLLMScheduler


class HeadroomAsyncScheduler(HeadroomVLLMScheduler, AsyncScheduler):
    """Keep Headroom's admission wrapper and vLLM's native in-flight bookkeeping.

    Cooperative super() places AsyncScheduler before the common Scheduler base.
    Synchronous pacing models cannot infer completed work from async dispatches.
    """

    def __init__(self, *args, **kwargs):
        if HeadroomVLLMConfig.from_env().policy not in (
            "fcfs_instrumented",
            "headroom_adaptive_v2",
        ):
            raise ValueError("Async pilot requires unpaced v2 or instrumented FCFS")
        super().__init__(*args, **kwargs)
