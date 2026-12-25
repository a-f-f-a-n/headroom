"""Unmodified vLLM baseline runner for real GPU experiments (e.g., Colab L4/T4).

Supports:
- Streaming async token timing (TTFT, TTFAT for Qwen3 ``</think>`` reasoning models, ITL, E2E)
- Background ``nvidia-smi`` GPU utilization & memory sampling
- Reproducible prompt generation and structured JSONL output
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from headroom.metrics.collector import compute_metrics, save_records_jsonl
from headroom.profiling.gpu_monitor import GpuMonitor
from headroom.types import RequestRecord


@dataclass
class VLLMRunConfig:
    model: str = "Qwen/Qwen3-0.6B"
    gpu_memory_utilization: float = 0.80
    max_model_len: int = 2048
    max_num_seqs: int = 32
    max_num_batched_tokens: int = 2048
    enable_prefix_caching: bool = True
    dtype: str = "auto"
    num_prompts: int = 24
    arrival_rate_rps: float = 1.5
    max_tokens_interactive: int = 96
    max_tokens_reasoning: int = 384
    reasoning_fraction: float = 0.35
    enable_thinking: bool = True
    seed: int = 42
    output_dir: str = "results/gpu_baseline"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_prompts(cfg: VLLMRunConfig) -> list[dict[str, Any]]:
    import random

    rng = random.Random(cfg.seed)
    interactive_pool = [
        "Explain the difference between a process and a thread in three concise sentences.",
        "What is PagedAttention in LLM serving? Answer briefly.",
        "Summarize why KV cache memory grows linearly with output length.",
        "Give two pros and two cons of First-Come First-Served scheduling.",
        "In one paragraph, explain continuous batching versus static batching.",
    ]
    reasoning_pool = [
        "A server has 100 KV blocks. Request A uses 35 blocks and Request B uses 40 blocks. "
        "Two new requests arrive needing 20 and 15 blocks respectively. Step through what happens "
        "with and without a 10% safety reserve, and explain which policy avoids preemption.",
        "Calculate the total BF16 KV cache bytes for a single 4096-token sequence on a model with "
        "28 layers, 8 KV heads, and head dimension 128. Show every multiplication step clearly.",
        "Compare Earliest Deadline First (EDF) and Least Slack Time First (LSTF) on two requests: "
        "R1 has deadline 5s and estimated remaining work 4.5s; R2 has deadline 4s and estimated "
        "remaining work 0.5s. Which finishes both if scheduled first? Reason step by step.",
    ]
    prompts: list[dict[str, Any]] = []
    t = 0.0
    for i in range(cfg.num_prompts):
        t += rng.expovariate(cfg.arrival_rate_rps)
        is_reasoning = rng.random() < cfg.reasoning_fraction
        text = rng.choice(reasoning_pool if is_reasoning else interactive_pool)
        prompts.append(
            {
                "request_id": f"gpu-{i:04d}",
                "arrival_time_s": round(t, 4),
                "workload_class": "reasoning" if is_reasoning else "interactive",
                "prompt": text,
                "max_tokens": cfg.max_tokens_reasoning if is_reasoning else cfg.max_tokens_interactive,
                "enable_thinking": is_reasoning and cfg.enable_thinking,
            }
        )
    return prompts


async def _run_async(cfg: VLLMRunConfig) -> dict[str, Any]:
    import vllm
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    prompts = _build_prompts(cfg)

    engine_args = AsyncEngineArgs(
        model=cfg.model,
        dtype=cfg.dtype,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        max_model_len=cfg.max_model_len,
        max_num_seqs=cfg.max_num_seqs,
        max_num_batched_tokens=cfg.max_num_batched_tokens,
        enable_prefix_caching=cfg.enable_prefix_caching,
        seed=cfg.seed,
        enforce_eager=False,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)

    # Warm-up (excluded from metrics)
    warmup_sp = SamplingParams(temperature=0.0, max_tokens=16)
    async for _ in engine.generate("Warmup: hello.", warmup_sp, request_id="warmup-0"):
        pass

    monitor = GpuMonitor(interval_s=0.2)
    monitor.start()
    t_start = time.perf_counter()

    records: list[RequestRecord] = []

    async def handle_one(item: dict[str, Any]) -> None:
        delay = item["arrival_time_s"]
        if delay > 0:
            await asyncio.sleep(delay)

        messages = [{"role": "user", "content": item["prompt"]}]
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=item["enable_thinking"],
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        prompt_tok_len = len(tokenizer.encode(rendered, add_special_tokens=False))
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=item["max_tokens"],
        )

        arr = time.perf_counter() - t_start
        first_tok: float | None = None
        first_ans: float | None = None
        tok_times: list[float] = []
        last_len = 0
        saw_think_end = not item["enable_thinking"]
        final_text = ""

        try:
            async for output in engine.generate(rendered, sp, request_id=item["request_id"]):
                now = time.perf_counter() - t_start
                out = output.outputs[0]
                final_text = out.text
                cur_len = len(out.token_ids)
                if cur_len > last_len:
                    if first_tok is None:
                        first_tok = now
                    tok_times.extend([now] * (cur_len - last_len))
                    last_len = cur_len
                if not saw_think_end and "</think>" in final_text:
                    saw_think_end = True
                    first_ans = now
            comp = time.perf_counter() - t_start
            if first_ans is None:
                first_ans = first_tok
            reasoning_toks = 0
            if "</think>" in final_text:
                r_part = final_text.split("</think>", 1)[0]
                reasoning_toks = len(tokenizer.encode(r_part, add_special_tokens=False))
            records.append(
                RequestRecord(
                    request_id=item["request_id"],
                    workload_class=item["workload_class"],
                    arrival_time_s=arr,
                    prompt_tokens=prompt_tok_len,
                    cached_prefix_tokens=0,
                    output_tokens=last_len,
                    reasoning_tokens=reasoning_toks,
                    first_scheduled_time_s=first_tok,
                    first_token_time_s=first_tok,
                    first_answer_token_time_s=first_ans,
                    completion_time_s=comp,
                    token_timestamps_s=tok_times,
                    ttft_slo_s=1.5 if item["workload_class"] == "reasoning" else 0.6,
                    tpot_slo_s=0.06,
                    e2e_slo_s=28.0 if item["workload_class"] == "reasoning" else 6.0,
                    status="completed",
                    is_simulated=False,
                    policy_name="vllm_default_fcfs",
                )
            )
        except Exception as exc:
            records.append(
                RequestRecord(
                    request_id=item["request_id"],
                    workload_class=item["workload_class"],
                    arrival_time_s=arr,
                    prompt_tokens=prompt_tok_len,
                    cached_prefix_tokens=0,
                    output_tokens=last_len,
                    reasoning_tokens=0,
                    first_scheduled_time_s=first_tok,
                    first_token_time_s=first_tok,
                    first_answer_token_time_s=first_ans,
                    completion_time_s=time.perf_counter() - t_start,
                    status="failed",
                    error=str(exc),
                    is_simulated=False,
                    policy_name="vllm_default_fcfs",
                )
            )

    await asyncio.gather(*(handle_one(p) for p in prompts))
    makespan = time.perf_counter() - t_start
    monitor.stop()

    records.sort(key=lambda r: (r.arrival_time_s, r.request_id))
    save_records_jsonl(records, out_dir / "records.jsonl")
    summary = compute_metrics(
        records=records,
        policy_name="vllm_default_fcfs",
        workload=f"gpu_{cfg.model.split('/')[-1]}",
        is_simulated=False,
        makespan_s=makespan,
    )
    payload = {
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "config": cfg.to_dict(),
        "gpu": monitor.summary(),
        "metrics": summary.to_dict(),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "gpu_samples.json").write_text(json.dumps(monitor.to_dicts(), indent=2), encoding="utf-8")
    return payload


def run_vllm_baseline(cfg: VLLMRunConfig) -> dict[str, Any]:
    """Run the unmodified vLLM AsyncLLMEngine baseline and save raw + summary JSON."""
    return asyncio.run(_run_async(cfg))
