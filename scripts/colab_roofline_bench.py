"""Measure concurrent decode step latency (B x L) and inspect vLLM 0.35.0 offloading args."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import inspect
import json
import statistics
import time
from pathlib import Path
from typing import Any


def _inspect_offloading() -> dict[str, Any]:
    """Inspect AsyncEngineArgs, CacheConfig, KVTransferConfig, and OffloadingConnector."""
    info: dict[str, Any] = {}
    try:
        import vllm

        info["vllm_version"] = getattr(vllm, "__version__", "unknown")
    except Exception as exc:
        info["vllm_import_error"] = str(exc)
        return info

    try:
        from vllm.engine.arg_utils import AsyncEngineArgs

        kw = ("offload", "swap", "connector", "kv_transfer", "cpu_offload", "kv_cache")
        fields = [f.name for f in dataclasses.fields(AsyncEngineArgs)]
        info["async_engine_args_offload_fields"] = [
            name for name in fields if any(k in name.lower() for k in kw)
        ]
        info["async_engine_args_defaults"] = {
            f.name: repr(f.default) if f.default is not dataclasses.MISSING else "<REQUIRED>"
            for f in dataclasses.fields(AsyncEngineArgs)
            if any(k in f.name.lower() for k in ("offload", "swap", "kv_transfer", "kv_offload"))
        }
    except Exception as exc:
        info["async_engine_args_error"] = str(exc)

    try:
        from vllm.config import CacheConfig

        info["cache_config_fields"] = [
            f.name
            for f in dataclasses.fields(CacheConfig)
            if any(k in f.name.lower() for k in ("offload", "swap", "cpu", "block", "prefix", "kv"))
        ]
    except Exception as exc:
        info["cache_config_error"] = str(exc)

    try:
        from vllm.config import KVTransferConfig

        info["kv_transfer_config_fields"] = [f.name for f in dataclasses.fields(KVTransferConfig)]
    except Exception as exc:
        info["kv_transfer_config_error"] = str(exc)

    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        registry = getattr(KVConnectorFactory, "_registry", {})
        info["kv_connector_registry"] = sorted(str(k) for k in registry.keys())
        try:
            info["kv_connector_factory_source"] = inspect.getsource(KVConnectorFactory)[:4000]
        except Exception:
            pass
    except Exception as exc:
        info["kv_connector_factory_error"] = str(exc)

    for mod_name in (
        "vllm.v1.kv_offload.factory",
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker",
    ):
        try:
            __import__(mod_name)
            info.setdefault("present_offload_modules", []).append(mod_name)
        except Exception as exc:
            info.setdefault("missing_offload_modules", {})[mod_name] = str(exc)

    return info


async def _run_sweep(
    model: str,
    batch_sizes: list[int],
    kv_lengths: list[int],
    decode_steps: int,
    gpu_memory_utilization: float,
    dtype: str,
    max_model_len: int,
    out_path: Path,
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    tokenizer = AutoTokenizer.from_pretrained(model)
    field_names = {f.name for f in dataclasses.fields(AsyncEngineArgs)}
    kwargs: dict[str, Any] = {
        "model": model,
        "dtype": dtype,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "max_num_seqs": max(64, max(batch_sizes)),
        "max_num_batched_tokens": max(2048, max(kv_lengths) + 256),
        "enable_prefix_caching": False,
        "enforce_eager": False,
        "async_scheduling": False,
    }
    kwargs = {k: v for k, v in kwargs.items() if k in field_names}
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**kwargs))

    # Build distinct token IDs so each prompt has exact length L with zero prefix sharing.
    vocab_ids = list(range(1000, 10000))
    warmup_sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    await asyncio.gather(
        *(
            _consume(engine, [vocab_ids[(i * 131 + j) % len(vocab_ids)] for j in range(128)], warmup_sp, f"warm-{i}")
            for i in range(4)
        )
    )

    sweep_points: list[dict[str, Any]] = []
    prefill_points: list[dict[str, Any]] = []

    # 1. Isolated prefill latency at kv_lengths for accurate prefill slope cross-check.
    for kv_len in sorted(set(kv_lengths + [256, 2048])):
        if kv_len + 16 > max_model_len:
            continue
        p_ids = [vocab_ids[(7919 + j * 17) % len(vocab_ids)] for j in range(kv_len)]
        sp = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
        durs = []
        for rep in range(3):
            t0 = time.perf_counter()
            ttft = None
            async for out in engine.generate({"prompt_token_ids": p_ids}, sp, request_id=f"pf-{kv_len}-{rep}"):
                if ttft is None and len(out.outputs[0].token_ids) >= 1:
                    ttft = time.perf_counter() - t0
            if ttft is not None:
                durs.append(ttft * 1000.0)
        if durs:
            prefill_points.append(
                {
                    "kv_len": kv_len,
                    "median_ttft_ms": round(statistics.median(durs), 3),
                    "samples_ms": [round(x, 3) for x in durs],
                }
            )
            print(f"[roofline] prefill L={kv_len}: {statistics.median(durs):.2f} ms", flush=True)

    # 2. Pure-decode step latency across concurrent (B, L).
    for kv_len in kv_lengths:
        for b in batch_sizes:
            if kv_len + decode_steps + 16 > max_model_len:
                continue
            prompts = [
                {"prompt_token_ids": [vocab_ids[(b * 997 + i * 313 + j * 7 + kv_len) % len(vocab_ids)] for j in range(kv_len)]}
                for i in range(b)
            ]
            sp = SamplingParams(temperature=0.0, max_tokens=decode_steps, ignore_eos=True)
            req_times: dict[str, list[float]] = {}

            async def _run_one(
                idx: int,
                prompt_in: dict[str, Any],
                _b: int = b,
                _kv_len: int = kv_len,
                _sp: Any = sp,
                _req_times: dict[str, list[float]] = req_times,
            ) -> None:
                rid = f"sw-b{_b}-l{_kv_len}-r{idx}"
                ts: list[float] = []
                last_len = 0
                async for out in engine.generate(prompt_in, _sp, request_id=rid):
                    now = time.perf_counter()
                    cur_len = len(out.outputs[0].token_ids)
                    if cur_len > last_len:
                        ts.extend([now] * (cur_len - last_len))
                        last_len = cur_len
                _req_times[rid] = ts

            try:
                await asyncio.gather(*(_run_one(i, p) for i, p in enumerate(prompts)))
            except Exception as exc:
                print(f"[roofline] SKIP B={b} L={kv_len}: {exc}", flush=True)
                sweep_points.append({"batch_size": b, "kv_len": kv_len, "error": str(exc)})
                continue

            # Steady-state window: after ALL requests have emitted >= 3 tokens, before ANY finishes.
            start_t = max(ts[2] for ts in req_times.values() if len(ts) >= 4)
            end_t = min(ts[-2] for ts in req_times.values() if len(ts) >= 4)
            # Compute per-request ITLs strictly inside [start_t, end_t].
            itls_ms: list[float] = []
            for ts in req_times.values():
                for t_prev, t_cur in zip(ts, ts[1:], strict=False):
                    if t_prev >= start_t and t_cur <= end_t and t_cur > t_prev:
                        itls_ms.append((t_cur - t_prev) * 1000.0)
            if not itls_ms:
                # Fallback to middle half of each sequence's ITLs.
                for ts in req_times.values():
                    lo = max(1, len(ts) // 4)
                    hi = max(lo + 1, (3 * len(ts)) // 4)
                    for t_prev, t_cur in zip(ts[lo:hi], ts[lo + 1 : hi + 1], strict=False):
                        if t_cur > t_prev:
                            itls_ms.append((t_cur - t_prev) * 1000.0)

            med_ms = statistics.median(itls_ms)
            p90_ms = sorted(itls_ms)[min(len(itls_ms) - 1, int(0.9 * len(itls_ms)))]
            row = {
                "batch_size": b,
                "kv_len": kv_len,
                "median_step_ms": round(med_ms, 4),
                "p90_step_ms": round(p90_ms, 4),
                "num_itl_samples": len(itls_ms),
                "agg_tok_s": round(b * 1000.0 / max(1e-3, med_ms), 2),
            }
            sweep_points.append(row)
            print(
                f"[roofline] B={b:2d} L={kv_len:4d} med_step={med_ms:6.2f}ms agg={row['agg_tok_s']:7.1f} tok/s",
                flush=True,
            )

    _ = tokenizer  # keeps explicit import check for tokenizer availability
    payload = {
        "model": model,
        "dtype": dtype,
        "batch_sizes": batch_sizes,
        "kv_lengths": kv_lengths,
        "decode_steps": decode_steps,
        "engine_args": kwargs,
        "prefill_points": prefill_points,
        "sweep_points": sweep_points,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


async def _consume(engine: Any, prompt_ids: list[int], sp: Any, rid: str) -> None:
    async for _ in engine.generate({"prompt_token_ids": prompt_ids}, sp, request_id=rid):
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32")
    parser.add_argument("--kv-lengths", default="128,512,1024")
    parser.add_argument("--decode-steps", type=int, default=48)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--dtype", default="half")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    if args.inspect_only:
        info = _inspect_offloading()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(json.dumps(info, indent=2), flush=True)
        return

    bs = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    ls = [int(x) for x in args.kv_lengths.split(",") if x.strip()]
    asyncio.run(
        _run_sweep(
            model=args.model,
            batch_sizes=bs,
            kv_lengths=ls,
            decode_steps=args.decode_steps,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            out_path=out_path,
        )
    )


if __name__ == "__main__":
    main()
