"""Measure synchronous mixed turns on an already provisioned GPU. No allocation."""

import argparse
import asyncio
import json
import os
from itertools import product
from pathlib import Path
from random import Random

from benchmarks.simulation.sweep import write
from headroom.engine.step_cost import t4_cost
from headroom.engine.vllm_runner import _normalize_vllm_req_id as normalize


def matrix(repeats):
    if repeats < 1:
        raise ValueError("Expected positive repetitions")
    # Leave capacity for 32 generated tokens and page rounding in 137 64-token blocks.
    cases = [
        (b, context, p)
        for b, context, p in product(
            (1, 2, 4, 8, 16, 32), (128, 512, 1024, 2048, 4096), (32, 64, 128, 256, 512, 1024)
        )
        if b * (context + 64) + p + 64 <= 137 * 64
    ] * repeats
    Random(1410).shuffle(cases)
    return cases


def measure(events, cases):
    steps = [e for e in events if e["event"] == "step"]
    observed = {}
    for s, nxt in zip(steps, steps[1:], strict=False):
        grants = {normalize(k): v for k, v in s["allocations"].items()}
        for key in grants:
            if not key.startswith("probe-"):
                continue
            i = int(key.split("-")[1])
            if i in observed:
                continue
            b, _, p = cases[i]
            streams = {f"stream-{i}-{j}" for j in range(b)}
            ready = {normalize(k) for k in s["ready_decodes"]}
            agreed = (
                grants == {key: p, **dict.fromkeys(streams, 1)}
                and ready == streams
                and nxt["step"] == s["step"] + 1
                and bool(streams.intersection(map(normalize, nxt["allocations"])))
            )
            dt = 1000 * (nxt["monotonic_s"] - s["monotonic_s"])
            observed[i] = dict(
                matched=agreed,
                decoders=len(ready),
                prompt=grants[key],
                kv=s["kv_before"],
                gap_ms=dt,
                predicted_ms=t4_cost().predict(p, b, s["kv_before"]) if agreed else None,
            )
    for i, (b, c, p) in enumerate(cases):
        empty = dict(
            matched=False, decoders=None, prompt=None, kv=None, gap_ms=None, predicted_ms=None
        )
        yield dict(index=i, target_decoders=b, context=c, target_prompt=p, **observed.get(i, empty))


async def trial(engine, params, i, case):
    b, context, p = case
    started = [asyncio.Event() for _ in range(b)]

    async def request(key, n, limit, event=None):
        prompt = {"prompt_token_ids": [1000 + (j % 9000) for j in range(n)]}
        sampling = params(max_tokens=limit, temperature=0, ignore_eos=True)
        async for output in engine.generate(prompt, sampling, request_id=key):
            if event and output.outputs and output.outputs[0].token_ids:
                event.set()

    async with asyncio.TaskGroup() as tasks:
        for j, event in enumerate(started):
            tasks.create_task(request(f"stream-{i}-{j}", context, 32, event))
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in started)), timeout=120)
        await request(f"probe-{i}", p, 1)


async def run(root, cases, size="0.6B"):
    import vllm
    from transformers import __version__ as transformers_version
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    if (vllm.__version__, transformers_version) != ("0.35.0", "5.25.1"):
        raise RuntimeError("Use the pinned GPU environment")
    model = "Qwen/Qwen3-" + size
    revision = json.loads(Path("configs/qwen3_revisions.json").read_text())[model]
    root.mkdir(parents=True, exist_ok=False)
    trace = root.resolve() / "trace.jsonl"
    os.environ.update(
        HEADROOM_VLLM_POLICY="fcfs_instrumented",
        HEADROOM_VLLM_TRACE_PATH=str(trace),
        HEADROOM_VLLM_TRACE_INTERVAL="1",
    )
    args = AsyncEngineArgs(
        model=model,
        revision=revision,
        tokenizer_revision=revision,
        async_scheduling=False,
        dtype="float16",
        enable_prefix_caching=False,
        scheduler_cls="headroom.engine.vllm_scheduler.HeadroomVLLMScheduler",
        max_model_len=8192,
        max_num_seqs=33,
        max_num_batched_tokens=2048,
        kv_cache_memory_bytes=(4096 if size == "4B" else 960) * 1024**2,
    )
    engine = AsyncLLMEngine.from_engine_args(args)
    try:
        for i, case in enumerate(cases):
            await trial(engine, vllm.SamplingParams, i, case)
    finally:
        engine.shutdown()
    with trace.open() as f:
        rows = list(measure(map(json.loads, f), cases))
    # Index zero is the warm-up. Keep every other case, including mismatches.
    write(root / "mixed.csv", rows[1:])
    if not any(r["matched"] for r in rows[1:]):
        raise RuntimeError("No requested batch shape was observed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model", default="0.6B", choices=["0.6B", "4B"])
    a = parser.parse_args()
    asyncio.run(run(a.output, [(4, 128, 128), *matrix(a.repeats)], a.model))
