"""vLLM benchmark runner for real GPU experiments (e.g., Colab L4/T4).

Supports:
- Streaming async token timing (TTFT, TTFAT via Qwen3 ``</think>`` token ID, ITL, E2E)
- Isolated sequential calibration, heterogeneous, memory-constrained, bursty,
  shared-prefix, and low-load workload modes
- Optional custom ``scheduler_cls``, explicit ``kv_cache_memory_bytes``, and
  scheduler trace JSONL ingestion for real preemption & KV-occupancy metrics
- Background ``nvidia-smi`` GPU utilization & memory sampling
- Reproducible prompt generation and structured JSONL/JSON output
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from headroom.metrics.collector import compute_metrics, save_records_jsonl
from headroom.profiling.gpu_monitor import GpuMonitor
from headroom.types import RequestRecord

WORKLOAD_MODES = (
    "capacity", "sustained", "azure", "burst",
    "mixed_lookup",
    "graded",
    "graded_holdout",
    "calibration",
    "heterogeneous",
    "memory_constrained",
    "bursty",
    "shared_prefix",
    "low_load",
    "diverse_memory_constrained",
    "regime_shift",
    "natural_4b_pressure",
)


@dataclass
class VLLMRunConfig:
    model: str = "Qwen/Qwen3-0.6B"
    revision: str | None = None
    gpu_memory_utilization: float = 0.80
    kv_cache_memory_bytes: int | None = None
    scheduler_cls: str | None = None
    async_scheduling: bool = False
    enforce_eager: bool = False
    kv_offloading_size: float | None = None
    kv_offloading_backend: str | None = None
    kv_transfer_config: dict[str, Any] | None = None
    max_model_len: int = 2048
    max_num_seqs: int = 32
    max_num_batched_tokens: int = 2048
    enable_prefix_caching: bool = True
    dtype: str = "auto"
    workload_mode: str = "heterogeneous"
    policy_label: str = "vllm_default_fcfs"
    trace_path: str | None = None
    isolated: bool = False
    profile: bool = False
    fixed_output_length: bool = False
    num_prompts: int = 24
    arrival_rate_rps: float = 1.5
    max_tokens_interactive: int = 96
    max_tokens_reasoning: int = 768
    max_tokens_long_context: int = 256
    reasoning_fraction: float = 0.40
    enable_thinking: bool = True
    adaptive_thinking: bool = False
    seed: int = 42
    output_dir: str = "results/gpu_baseline"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _repeat_to_approx_words(base_text: str, target_words: int) -> str:
    words = base_text.split()
    out: list[str] = []
    idx = 0
    while len(out) < target_words:
        out.append(words[idx % len(words)])
        idx += 1
    return " ".join(out)


def _build_prompts(cfg: VLLMRunConfig) -> list[dict[str, Any]]:
    if cfg.workload_mode not in WORKLOAD_MODES:
        raise ValueError(
            f"Unknown workload_mode {cfg.workload_mode!r}. Expected one of {WORKLOAD_MODES}."
        )

    if cfg.workload_mode in ("capacity", "sustained", "azure", "burst"):
        from headroom.workloads.capacity import capacity, replay
        return capacity(cfg) if cfg.workload_mode in ("capacity", "sustained") else replay(cfg)
    if cfg.workload_mode == "mixed_lookup":
        from headroom.workloads.graded import mixed_lookup

        return mixed_lookup(cfg)
    if cfg.workload_mode in ("graded", "graded_holdout"):
        from headroom.workloads.graded import graded

        return graded(cfg)
    if cfg.workload_mode == "diverse_memory_constrained":
        from headroom.workloads.diverse_prompts import build_diverse_memory_constrained_prompts

        return build_diverse_memory_constrained_prompts(
            num_prompts=cfg.num_prompts,
            arrival_rate_rps=cfg.arrival_rate_rps,
            seed=cfg.seed,
            max_tokens_interactive=cfg.max_tokens_interactive,
            max_tokens_reasoning=cfg.max_tokens_reasoning,
            max_tokens_long_context=cfg.max_tokens_long_context,
            enable_thinking=cfg.enable_thinking,
            fixed_output_length=cfg.fixed_output_length,
        )

    if cfg.workload_mode == "regime_shift":
        from headroom.workloads.diverse_prompts import build_regime_shift_prompts

        return build_regime_shift_prompts(
            num_prompts=cfg.num_prompts,
            seed=cfg.seed,
            max_tokens_interactive=cfg.max_tokens_interactive,
            max_tokens_reasoning=cfg.max_tokens_reasoning,
            max_tokens_long_context=cfg.max_tokens_long_context,
            enable_thinking=cfg.enable_thinking,
            fixed_output_length=cfg.fixed_output_length,
        )

    if cfg.workload_mode == "natural_4b_pressure":
        from headroom.workloads.diverse_prompts import build_natural_4b_pressure_prompts

        return build_natural_4b_pressure_prompts(
            num_prompts=cfg.num_prompts,
            arrival_rate_rps=cfg.arrival_rate_rps,
            seed=cfg.seed,
            max_tokens_interactive=cfg.max_tokens_interactive,
            max_tokens_reasoning=cfg.max_tokens_reasoning,
            max_tokens_long_context=cfg.max_tokens_long_context,
            enable_thinking=cfg.enable_thinking,
            fixed_output_length=cfg.fixed_output_length,
        )

    rng = random.Random(cfg.seed)

    interactive_pool = [
        "Explain the difference between a process and a thread in three concise sentences.",
        "What is PagedAttention in LLM serving? Answer briefly.",
        "Summarize why KV cache memory grows linearly with output length.",
        "Give two pros and two cons of First-Come First-Served scheduling.",
        "In one paragraph, explain continuous batching versus static batching.",
    ]
    reasoning_pool = [
        "What is 17 * 24 + 13? Verify your arithmetic once and give only the final number.",
        "A server has 100 KV blocks; A uses 35 and B uses 40. Two new requests need 20 and 15 blocks. "
        "State briefly which fits without preemption with a 10% safety reserve.",
        "A tank fills at 6 L/min and leaks at 2 L/min. How many minutes to fill 48 L starting empty? "
        "Double-check and conclude concisely.",
        "Compare Earliest Deadline First (EDF) and Least Slack Time First (LSTF) on two requests: "
        "R1 has deadline 5s and estimated remaining work 4.5s; R2 has deadline 4s and estimated "
        "remaining work 0.5s. Which finishes both if scheduled first? Reason step by step.",
    ]
    long_doc_base = (
        "Distributed LLM inference systems separate request queuing, admission control, KV cache "
        "block allocation, chunked prefill batching, decode scheduling, and preemption recovery. "
        "PagedAttention maps logical sequence blocks onto non-contiguous physical GPU memory pages "
        "so variable-length sequences share a unified pool without contiguous fragmentation. "
        "Under mixed interactive and chain-of-thought workloads, long decode traces steadily consume "
        "physical blocks and can trigger cascading recomputation preemptions if admission is blind. "
    )
    prefix_docs = [
        f"System Document {k}: " + _repeat_to_approx_words(f"[Topic {k}] " + long_doc_base, 360)
        for k in range(4)
    ]
    prefix_questions = [
        "Based on the document, state in two sentences why PagedAttention avoids fragmentation.",
        "List two mechanisms from the document that interact under memory pressure.",
        "Summarize the core tradeoff described between admission control and preemption.",
        "Why do long chain-of-thought requests amplify KV cache pressure? Answer concisely.",
    ]

    prompts: list[dict[str, Any]] = []

    if cfg.workload_mode == "calibration":
        # 12 sequential points spanning prompt lengths & output lengths (zero concurrency)
        specs = [
            (64, 32),
            (64, 64),
            (64, 128),
            (192, 32),
            (192, 128),
            (384, 32),
            (384, 128),
            (768, 64),
            (768, 128),
            (1280, 32),
            (1280, 64),
            (1280, 256),
        ]
        for i, (prompt_tokens_approx, out_toks) in enumerate(specs):
            target_words = max(16, int(prompt_tokens_approx * 0.72))
            text = (
                f"Calibration sample {i}. Read this passage and summarize key systems points.\n"
                + _repeat_to_approx_words(long_doc_base, target_words)
            )
            prompts.append(
                {
                    "request_id": f"cal-{i:04d}",
                    "arrival_time_s": 0.0,
                    "workload_class": "interactive",
                    "prompt": text,
                    "max_tokens": out_toks,
                    "enable_thinking": False,
                    "ignore_eos": True,
                    "prefix_group_id": None,
                }
            )
        return prompts

    t = 0.0
    for i in range(cfg.num_prompts):
        if cfg.workload_mode == "bursty":
            in_spike = (i % 12) < 6
            rate = cfg.arrival_rate_rps * (4.0 if in_spike else 0.4)
            t += rng.expovariate(max(0.05, rate))
        elif cfg.workload_mode == "low_load":
            t += rng.expovariate(0.7)
        else:
            t += rng.expovariate(max(0.05, cfg.arrival_rate_rps))

        if cfg.workload_mode == "shared_prefix":
            g = i % len(prefix_docs)
            q = rng.choice(prefix_questions)
            prompts.append(
                {
                    "request_id": f"pfx-{i:04d}",
                    "arrival_time_s": round(t, 4),
                    "workload_class": "shared_prefix",
                    "prompt": f"{prefix_docs[g]}\n\nQuestion ({i}): {q}",
                    "max_tokens": cfg.max_tokens_interactive,
                    "enable_thinking": False,
                    "ignore_eos": cfg.fixed_output_length,
                    "prefix_group_id": f"prefix-{g}",
                }
            )
            continue

        if cfg.workload_mode == "memory_constrained":
            u = rng.random()
            if u < 0.45:
                target_words = rng.randint(420, 650)
                text = (
                    f"Request {i} context:\n"
                    + _repeat_to_approx_words(f"[Doc-{i}] " + long_doc_base, target_words)
                    + "\n\nSummarize the scheduling implications in detail."
                )
                prompts.append(
                    {
                        "request_id": f"lng-{i:04d}",
                        "arrival_time_s": round(t, 4),
                        "workload_class": "long_context",
                        "prompt": text,
                        "max_tokens": cfg.max_tokens_long_context,
                        "enable_thinking": False,
                        "ignore_eos": cfg.fixed_output_length,
                        "prefix_group_id": None,
                    }
                )
            elif u < 0.80:
                text = f"[Case {i}] " + rng.choice(reasoning_pool)
                prompts.append(
                    {
                        "request_id": f"rea-{i:04d}",
                        "arrival_time_s": round(t, 4),
                        "workload_class": "reasoning",
                        "prompt": text,
                        "max_tokens": cfg.max_tokens_reasoning,
                        "enable_thinking": cfg.enable_thinking,
                        "ignore_eos": cfg.fixed_output_length,
                        "prefix_group_id": None,
                    }
                )
            else:
                text = f"[Q{i}] " + rng.choice(interactive_pool)
                prompts.append(
                    {
                        "request_id": f"int-{i:04d}",
                        "arrival_time_s": round(t, 4),
                        "workload_class": "interactive",
                        "prompt": text,
                        "max_tokens": cfg.max_tokens_interactive,
                        "enable_thinking": False,
                        "ignore_eos": cfg.fixed_output_length,
                        "prefix_group_id": None,
                    }
                )
            continue

        # heterogeneous, bursty, low_load
        is_reasoning = rng.random() < cfg.reasoning_fraction
        text = f"[ID-{i}] " + rng.choice(reasoning_pool if is_reasoning else interactive_pool)
        prompts.append(
            {
                "request_id": f"{'rea' if is_reasoning else 'int'}-{i:04d}",
                "arrival_time_s": round(t, 4),
                "workload_class": "reasoning" if is_reasoning else "interactive",
                "prompt": text,
                "max_tokens": (
                    cfg.max_tokens_reasoning if is_reasoning else cfg.max_tokens_interactive
                ),
                "enable_thinking": is_reasoning and cfg.enable_thinking,
                "ignore_eos": cfg.fixed_output_length,
                "prefix_group_id": None,
            }
        )

    return prompts


def thinking_allowance(max_tokens: int, active: int) -> int:
    """Keep room for a visible answer. Use only load already observed at submission."""
    if max_tokens < 256 or active < 0:
        raise ValueError("Invalid reasoning limit or concurrency")
    return min(max_tokens - 128, max(512, 1536 - 128 * active))


def _slo_for_class(wclass: str) -> tuple[float, float | None, float, float]:
    """Return (ttft_slo_s, ttfat_slo_s, tpot_slo_s, e2e_slo_s)."""
    if wclass == "reasoning":
        return (1.5, 18.0, 0.06, 28.0)
    if wclass == "long_context":
        return (2.5, 2.5, 0.06, 22.0)
    if wclass == "shared_prefix":
        return (1.0, 1.0, 0.05, 7.0)
    return (0.6, 0.6, 0.05, 5.0)


_VLLM_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$")


def _normalize_vllm_req_id(rid: str) -> str:
    """Strip vLLM EngineCore's appended ``-<8-hex>`` suffix if present."""
    return _VLLM_SUFFIX_RE.sub("", rid)


def _ingest_trace(trace_path: str | Path | None) -> dict[str, Any]:
    """Parse optional scheduler trace JSONL for real preemptions & KV occupancy."""
    empty: dict[str, Any] = {
        "has_trace": False,
        "per_request_preemptions": {},
        "per_request_recomputed": {},
        "per_request_cached": {},
        "peak_kv_occupancy": None,
        "mean_kv_occupancy": None,
        "scheduler_overhead_ms": None,
        "num_trace_steps": 0,
        "num_trace_preemptions": 0,
    }
    if not trace_path:
        return empty
    p = Path(trace_path)
    if not p.exists():
        return empty

    lifecycle = {"enqueue": {}, "admit": {}}
    preemptions: dict[str, int] = {}
    recomputed: dict[str, int] = {}
    cached: dict[str, int] = {}
    kv_usages: list[float] = []
    sched_overhead_s = 0.0
    has_overhead = False
    num_preempt_events = 0
    seen_real_admit = False

    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = ev.get("event")
            raw_rid = ev.get("request_id")
            norm_rid = _normalize_vllm_req_id(str(raw_rid)) if raw_rid else ""
            if etype in lifecycle and norm_rid and "monotonic_s" in ev:
                lifecycle[etype].setdefault(norm_rid, ev["monotonic_s"])
            if etype == "step":
                if not seen_real_admit:
                    continue
                if ev.get("kv_usage") is not None:
                    kv_usages.append(float(ev["kv_usage"]))
                if ev.get("overhead_s") is not None:
                    sched_overhead_s += float(ev["overhead_s"])
                    has_overhead = True
            elif etype == "preempt":
                if norm_rid.startswith("warmup-"):
                    continue
                if norm_rid:
                    preemptions[norm_rid] = preemptions.get(norm_rid, 0) + 1
                    recomputed[norm_rid] = recomputed.get(norm_rid, 0) + int(
                        ev.get("recomputed_tokens", 0)
                    )
                num_preempt_events += 1
            elif etype == "admit":
                if norm_rid.startswith("warmup-"):
                    continue
                if norm_rid:
                    seen_real_admit = True
                    if ev.get("cached_tokens"):
                        cached[norm_rid] = max(cached.get(norm_rid, 0), int(ev["cached_tokens"]))

    return {
        "has_trace": True,
        "lifecycle": lifecycle,
        "per_request_preemptions": preemptions,
        "per_request_recomputed": recomputed,
        "per_request_cached": cached,
        "peak_kv_occupancy": max(kv_usages) if kv_usages else None,
        "mean_kv_occupancy": (sum(kv_usages) / len(kv_usages)) if kv_usages else None,
        "scheduler_overhead_ms": sched_overhead_s * 1000.0 if has_overhead else None,
        "num_trace_steps": len(kv_usages),
        "num_trace_preemptions": num_preempt_events,
    }


def _build_engine_args_kwargs(cfg: VLLMRunConfig, async_engine_args_cls: Any) -> dict[str, Any]:
    """Safely filter optional engine args supported by the installed vLLM version."""
    field_names = {f.name for f in dataclasses.fields(async_engine_args_cls)}
    kwargs: dict[str, Any] = {
        "model": cfg.model,
        "dtype": cfg.dtype,
        "gpu_memory_utilization": cfg.gpu_memory_utilization,
        "max_model_len": cfg.max_model_len,
        "max_num_seqs": cfg.max_num_seqs,
        "max_num_batched_tokens": cfg.max_num_batched_tokens,
        "enable_prefix_caching": cfg.enable_prefix_caching,
        "seed": cfg.seed,
        "enforce_eager": cfg.enforce_eager,
    }
    if cfg.adaptive_thinking:
        from vllm.config.reasoning import ReasoningConfig

        kwargs["reasoning_config"] = ReasoningConfig(
            reasoning_start_str="<think>", reasoning_end_str="</think>"
        )
    if cfg.policy_label == "priority":
        kwargs["scheduling_policy"] = "priority"
    if cfg.revision:
        if not {"revision", "tokenizer_revision"} <= field_names:
            raise ValueError("Engine cannot pin revisions")
        kwargs.update(revision=cfg.revision, tokenizer_revision=cfg.revision)
    if cfg.kv_cache_memory_bytes is not None:
        if "kv_cache_memory_bytes" in field_names:
            kwargs["kv_cache_memory_bytes"] = cfg.kv_cache_memory_bytes
        elif "kv_cache_memory" in field_names:
            kwargs["kv_cache_memory"] = cfg.kv_cache_memory_bytes
    async_cls = "headroom.engine.async_scheduler.HeadroomAsyncScheduler"
    if cfg.async_scheduling:
        if "async_scheduling" not in field_names:
            raise ValueError("Installed engine does not support async scheduling")
        if cfg.scheduler_cls == "headroom.engine.vllm_scheduler.HeadroomVLLMScheduler":
            raise ValueError("Use HeadroomAsyncScheduler for async scheduling")
        if cfg.scheduler_cls and "scheduler_cls" not in field_names:
            raise ValueError("Installed engine cannot select an async scheduler")
    if cfg.scheduler_cls == async_cls and (
        not cfg.async_scheduling or cfg.policy_label not in ("headroom_adaptive_v2", "fcfs_instrumented", "guarded_v4_table")
    ):
        raise ValueError("Async adapter requires async scheduling with v2, calibrated v4 or instrumented FCFS")
    if cfg.scheduler_cls is not None and "scheduler_cls" in field_names:
        kwargs["scheduler_cls"] = cfg.scheduler_cls
    if "async_scheduling" in field_names:
        kwargs["async_scheduling"] = cfg.async_scheduling
    if cfg.kv_offloading_size is not None and "kv_offloading_size" in field_names:
        kwargs["kv_offloading_size"] = cfg.kv_offloading_size
    if cfg.kv_offloading_backend is not None and "kv_offloading_backend" in field_names:
        kwargs["kv_offloading_backend"] = cfg.kv_offloading_backend
    if cfg.kv_transfer_config is not None and "kv_transfer_config" in field_names:
        from vllm.config import KVTransferConfig

        kwargs["kv_transfer_config"] = KVTransferConfig(**cfg.kv_transfer_config)
    if cfg.revision:
        missing = set(kwargs) - field_names
        if cfg.scheduler_cls and "scheduler_cls" not in kwargs:
            missing.add("scheduler_cls")
        if (
            cfg.kv_cache_memory_bytes
            and not {"kv_cache_memory", "kv_cache_memory_bytes"} & kwargs.keys()
        ):
            missing.add("kv_cache_memory_bytes")
        if missing:
            raise ValueError(f"Unsupported experiment controls: {sorted(missing)}")
    return {k: v for k, v in kwargs.items() if k in field_names}


def answer_boundary(ids, observations, tokenizer, thinking, delimiter):
    """Map the first visible answer to the chunk that delivered it."""
    if thinking and delimiter not in ids:
        return len(ids), False, None, 0
    start = ids.index(delimiter) + 1 if thinking else 0
    visible = [i for i in range(start, len(ids)) if ids[i] not in tokenizer.all_special_ids]
    for i in visible:
        if tokenizer.decode(ids[i : i + 1], skip_special_tokens=True).strip():
            stamp = next(t for count, t in observations if count > i)
            return start, True if thinking else None, stamp, len(visible)
    return start, True if thinking else None, None, 0


async def _run_async(cfg: VLLMRunConfig) -> dict[str, Any]:
    import vllm
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    if not isinstance(think_end_id, int) or think_end_id < 0:
        raise ValueError("Missing thinking delimiter")
    if (
        tokenizer.encode("</think>", add_special_tokens=False) != [think_end_id]
        or think_end_id == tokenizer.unk_token_id
    ):
        raise ValueError("Unexpected thinking delimiter encoding")

    # Calibration disables prefix caching so every prompt is fully prefilled.
    if cfg.workload_mode == "calibration":
        cfg = dataclasses.replace(cfg, enable_prefix_caching=False)

    prompts = _build_prompts(cfg)

    engine_kwargs = _build_engine_args_kwargs(cfg, AsyncEngineArgs)
    if cfg.profile:
        from vllm.config import ProfilerConfig

        profile_dir = out_dir.resolve() / "profile"
        profile_dir.mkdir()
        profiler = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir=str(profile_dir),
            torch_profiler_with_stack=False,
            torch_profiler_record_shapes=False,
            torch_profiler_use_gzip=True,
        )
        engine_args = AsyncEngineArgs(**engine_kwargs, profiler_config=profiler)
    else:
        engine_args = AsyncEngineArgs(**engine_kwargs)
    engine = AsyncLLMEngine.from_engine_args(engine_args)

    # Warm-up across prompt lengths to compile Triton unified-attention shapes before timing.
    warmup_base = (
        "Warmup text covering attention shapes for continuous batching and paged KV cache. "
    )
    warmup_lengths = [32, 128, 384, 512]
    warmup_sp = SamplingParams(temperature=0.0, max_tokens=32)

    async def _warmup_one(idx: int, target_words: int) -> None:
        text = _repeat_to_approx_words(warmup_base, target_words)
        async for _ in engine.generate(text, warmup_sp, request_id=f"warmup-{idx}"):
            pass

    await asyncio.gather(*(_warmup_one(i, w) for i, w in enumerate(warmup_lengths)))

    if cfg.profile:
        await engine.start_profile()
    monitor = GpuMonitor(interval_s=0.2)
    monitor.start()
    t_start = time.monotonic()

    records: list[RequestRecord] = []

    def _render_prompt(prompt_text: str, enable_thinking: bool) -> str:
        messages = [{"role": "user", "content": prompt_text}]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            if cfg.revision:
                raise
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    sequential = cfg.isolated or cfg.workload_mode == "calibration"

    submitted = 0
    emitted = 0
    live = (out_dir / "live.jsonl").open("w")

    def publish_sample():
        from headroom.metrics.collector import is_slo_met

        gpu = monitor.samples[-1].utilization_pct if monitor.samples else None
        stamp = time.monotonic()
        sample = dict(
            t=stamp - t_start,
            clock=stamp,
            gpu=gpu,
            tokens=emitted,
            done=len(records),
            hits=sum(map(is_slo_met, records)),
        )
        live.write(json.dumps(sample) + "\n")
        live.flush()

    async def publish():
        while True:
            publish_sample()
            await asyncio.sleep(0.25)

    publisher = asyncio.create_task(publish())

    async def handle_one(item: dict[str, Any]) -> None:
        nonlocal submitted, emitted
        delay = item["arrival_time_s"]
        if delay > 0 and not sequential:
            await asyncio.sleep(max(0, t_start + delay - time.monotonic()))

        if "prompt_token_ids" in item:
            rendered = {"prompt_token_ids": item["prompt_token_ids"]}
            prompt_tok_len = len(item["prompt_token_ids"])
        else:
            rendered = _render_prompt(item["prompt"], item["enable_thinking"])
            prompt_tok_len = len(tokenizer.encode(rendered, add_special_tokens=False))
        active = submitted - len(records)
        submitted += 1
        budget = {}
        if cfg.adaptive_thinking and item["enable_thinking"]:
            budget["thinking_token_budget"] = thinking_allowance(item["max_tokens"], active)
        sp = SamplingParams(
            **budget,
            temperature=0.0,
            max_tokens=item["max_tokens"],
            ignore_eos=item.get("ignore_eos", False),
        )
        ttft_slo, ttfat_slo, tpot_slo, e2e_slo = _slo_for_class(item["workload_class"])

        arr = time.monotonic() - t_start
        first_tok: float | None = None
        first_ans: float | None = None
        observations = []
        finish = None
        tok_times: list[float] = []
        last_len = 0
        final_token_ids: list[int] = []
        final_text = ""

        try:
            priority = (
                int(item["workload_class"] != "interactive")
                if cfg.policy_label == "priority"
                else 0
            )
            async for output in engine.generate(
                rendered, sp, request_id=item["request_id"], priority=priority
            ):
                now = time.monotonic() - t_start
                out = output.outputs[0]
                token_ids = list(out.token_ids)
                cur_len = len(token_ids)
                final_token_ids = token_ids
                final_text = out.text
                if cur_len > last_len:
                    if first_tok is None:
                        first_tok = now
                    tok_times.append(now)
                    observations.append((cur_len, now))
                    emitted += cur_len-last_len
                    last_len = cur_len
                finish = out.finish_reason

            comp = time.monotonic() - t_start
            reasoning_toks, completed_thinking, first_ans, answer_tokens = answer_boundary(
                final_token_ids, observations, tokenizer, item["enable_thinking"], think_end_id
            )
            records.append(
                RequestRecord(
                    request_id=item["request_id"],
                    workload_class=item["workload_class"],
                    arrival_time_s=arr if sequential else delay,
                    prompt_tokens=prompt_tok_len,
                    cached_prefix_tokens=0,
                    output_tokens=last_len,
                    reasoning_tokens=reasoning_toks,
                    first_scheduled_time_s=None,
                    first_token_time_s=first_tok,
                    first_answer_token_time_s=first_ans,
                    completion_time_s=comp,
                    token_timestamps_s=tok_times if last_len == len(tok_times) else [],
                    ttft_slo_s=ttft_slo,
                    ttfat_slo_s=ttfat_slo,
                    tpot_slo_s=tpot_slo,
                    e2e_slo_s=e2e_slo,
                    status="completed" if finish in ("length", "stop") else "failed",
                    is_simulated=False,
                    policy_name=cfg.policy_label,
                    metadata={
                        "enable_thinking": item["enable_thinking"],
                        **budget,
                        "submitted_s": arr,
                        "finish_reason": finish,
                        "truncated": finish == "length",
                        "answer_tokens": answer_tokens,
                        "stream_chunks": observations,
                        "output_ids": final_token_ids,
                        "completed_thinking": completed_thinking,
                        "prefix_group_id": item.get("prefix_group_id"),
                        "regime_phase": item.get("regime_phase"),
                        "prompt_features": item.get("prompt_features"),
                        "think_end_token_id": think_end_id,
                        "output_preview": final_text[:120],
                    },
                )
            )
        except Exception as exc:
            records.append(
                RequestRecord(
                    request_id=item["request_id"],
                    workload_class=item["workload_class"],
                    arrival_time_s=arr if sequential else delay,
                    prompt_tokens=prompt_tok_len,
                    cached_prefix_tokens=0,
                    output_tokens=last_len,
                    reasoning_tokens=0,
                    first_scheduled_time_s=None,
                    first_token_time_s=first_tok,
                    first_answer_token_time_s=first_ans,
                    completion_time_s=time.monotonic() - t_start,
                    ttft_slo_s=ttft_slo,
                    ttfat_slo_s=ttfat_slo,
                    tpot_slo_s=tpot_slo,
                    e2e_slo_s=e2e_slo,
                    status="failed",
                    error=str(exc),
                    metadata={"submitted_s": arr, "enable_thinking": item["enable_thinking"]},
                    is_simulated=False,
                    policy_name=cfg.policy_label,
                )
            )

    try:
        if sequential:
            for p in prompts:
                await handle_one(p)
        else:
            await asyncio.gather(*(handle_one(p) for p in prompts))
        makespan = time.monotonic() - t_start
        publish_sample()
    finally:
        publisher.cancel()
        await asyncio.gather(publisher, return_exceptions=True)
        live.close()
        monitor.stop()
        if cfg.profile:
            await engine.stop_profile()
            from headroom.profiling.kernel_summary import summarize_profiles

            (out_dir / "kernel_summary.json").write_text(
                json.dumps(summarize_profiles(profile_dir), indent=2)
            )

    # Merge optional scheduler trace data (preemptions, recompute, KV occupancy)
    trace_info = _ingest_trace(cfg.trace_path)
    if trace_info["has_trace"]:
        for r in records:
            # Linux processes on this host share CLOCK_MONOTONIC.
            for event, key in (("enqueue", "engine_admitted_s"), ("admit", "first_schedule_s")):
                stamp = trace_info["lifecycle"][event].get(r.request_id)
                if stamp is not None:
                    offset = stamp - t_start
                    if (
                        r.metadata["submitted_s"]
                        <= offset
                        <= (r.first_token_time_s or r.completion_time_s)
                    ):
                        r.metadata[key] = offset
                    else:
                        r.metadata["clock_mismatch"] = True
            r.first_scheduled_time_s = r.metadata.get("first_schedule_s")
            if (
                r.first_scheduled_time_s is not None
                and r.metadata.get("engine_admitted_s", 0) > r.first_scheduled_time_s
            ):
                r.metadata["clock_mismatch"] = True
                r.first_scheduled_time_s = None
            r.num_preemptions = trace_info["per_request_preemptions"].get(r.request_id, 0)
            r.recomputed_tokens = trace_info["per_request_recomputed"].get(r.request_id, 0)
            r.cached_prefix_tokens = trace_info["per_request_cached"].get(r.request_id, 0)

    records.sort(key=lambda r: (r.arrival_time_s, r.request_id))
    save_records_jsonl(records, out_dir / "records.jsonl")
    summary = compute_metrics(
        records=records,
        policy_name=cfg.policy_label,
        workload=f"{cfg.workload_mode}_{cfg.model.split('/')[-1]}_s{cfg.seed}",
        is_simulated=False,
        makespan_s=makespan,
        peak_kv_occupancy=trace_info["peak_kv_occupancy"],
        mean_kv_occupancy=trace_info["mean_kv_occupancy"],
        scheduler_overhead_ms=trace_info["scheduler_overhead_ms"],
    )
    payload = {
        "monotonic_origin_s": t_start,
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "think_end_token_id": think_end_id,
        "engine_args_passed": engine_kwargs,
        "config": cfg.to_dict(),
        "gpu": monitor.summary(),
        "trace": {
            "has_trace": trace_info["has_trace"],
            "num_trace_steps": trace_info["num_trace_steps"],
            "num_trace_preemptions": trace_info["num_trace_preemptions"],
        },
        "metrics": summary.to_dict(),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, default=dataclasses.asdict), encoding="utf-8")
    (out_dir / "gpu_samples.json").write_text(
        json.dumps(monitor.to_dicts(), indent=2), encoding="utf-8"
    )
    return payload


def run_vllm_baseline(cfg: VLLMRunConfig) -> dict[str, Any]:
    """Run the vLLM AsyncLLMEngine benchmark and save raw + summary artifacts."""
    return asyncio.run(_run_async(cfg))
