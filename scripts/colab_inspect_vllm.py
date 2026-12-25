"""Inspect installed vLLM V1 scheduler internals and Qwen3 special token IDs."""

from __future__ import annotations

import dataclasses
import inspect
import json
from pathlib import Path


def main() -> None:
    import vllm
    from transformers import AutoTokenizer
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.core.sched import request_queue
    from vllm.v1.core.sched.scheduler import Scheduler

    out: dict = {
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "async_engine_args_relevant": [],
        "scheduler_methods": [m for m in dir(Scheduler) if not m.startswith("__")],
        "request_queue_source": inspect.getsource(request_queue),
        "scheduler_schedule_source": inspect.getsource(Scheduler.schedule),
        "scheduler_preempt_source": (
            inspect.getsource(Scheduler._preempt_request)
            if hasattr(Scheduler, "_preempt_request")
            else None
        ),
        "scheduler_init_source": inspect.getsource(Scheduler.__init__),
        "think_end_ids": {},
    }

    for f in dataclasses.fields(AsyncEngineArgs):
        if any(k in f.name for k in ("kv_cache", "scheduler", "async", "prefix", "preempt")):
            out["async_engine_args_relevant"].append(f.name)

    try:
        from vllm.v1.core.kv_cache_manager import KVCacheManager

        out["kv_cache_manager_methods"] = [m for m in dir(KVCacheManager) if not m.startswith("__")]
        out["kv_cache_manager_init"] = inspect.getsource(KVCacheManager.__init__)
        if hasattr(KVCacheManager, "usage"):
            out["kv_cache_manager_usage"] = inspect.getsource(KVCacheManager.usage.fget)
    except Exception as exc:
        out["kv_cache_manager_error"] = str(exc)

    try:
        from vllm.v1.request import Request

        out["request_init_source"] = inspect.getsource(Request.__init__)
    except Exception as exc:
        out["request_error"] = str(exc)

    for model_id in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"):
        try:
            tok = AutoTokenizer.from_pretrained(model_id)
            out["think_end_ids"][model_id] = {
                "</think>": tok.convert_tokens_to_ids("</think>"),
                "<think>": tok.convert_tokens_to_ids("<think>"),
            }
        except Exception as exc:
            out["think_end_ids"][model_id] = {"error": str(exc)}

    out_path = Path("/content/vllm_0_35_inspection.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("vllm_version:", out["vllm_version"])
    print("relevant args:", out["async_engine_args_relevant"])
    print("think_end_ids:", out["think_end_ids"])


if __name__ == "__main__":
    main()
