"""Measure empirical T4 PCIe D2H+H2D KV-transfer latency vs. vLLM prefill recompute time."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import statistics
import time
from pathlib import Path
from typing import Any


def _bench_pcie_kv_transfer(
    kv_lengths: list[int],
    bytes_per_token: int,
    label: str,
    reps: int = 12,
) -> list[dict[str, Any]]:
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required for PCIe KV transfer benchmark"
    rows: list[dict[str, Any]] = []
    for kv_len in kv_lengths:
        n_bytes = kv_len * bytes_per_token
        # Round up to multiple of 2 bytes for fp16 tensor storage.
        n_elems = max(1, (n_bytes + 1) // 2)
        gpu_buf = torch.empty(n_elems, dtype=torch.float16, device="cuda")
        cpu_buf = torch.empty(n_elems, dtype=torch.float16, pin_memory=True)
        # Touch memory + warmup transfers
        gpu_buf.zero_()
        for _ in range(3):
            cpu_buf.copy_(gpu_buf, non_blocking=True)
            gpu_buf.copy_(cpu_buf, non_blocking=True)
        torch.cuda.synchronize()

        d2h_ms: list[float] = []
        h2d_ms: list[float] = []
        rt_ms: list[float] = []
        for _ in range(reps):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            cpu_buf.copy_(gpu_buf, non_blocking=True)
            e1.record()
            gpu_buf.copy_(cpu_buf, non_blocking=True)
            e2.record()
            torch.cuda.synchronize()
            d_t = float(e0.elapsed_time(e1))
            h_t = float(e1.elapsed_time(e2))
            d2h_ms.append(d_t)
            h2d_ms.append(h_t)
            rt_ms.append(d_t + h_t)

        med_d2h = statistics.median(d2h_ms)
        med_h2d = statistics.median(h2d_ms)
        med_rt = statistics.median(rt_ms)
        mb = n_bytes / (1024 * 1024)
        rows.append(
            {
                "label": label,
                "kv_len": kv_len,
                "bytes_per_token": bytes_per_token,
                "kv_mib": round(mb, 3),
                "d2h_ms": round(med_d2h, 4),
                "h2d_ms": round(med_h2d, 4),
                "round_trip_ms": round(med_rt, 4),
                "d2h_gbps": round((n_bytes / 1e9) / max(1e-6, med_d2h / 1000.0), 2),
                "h2d_gbps": round((n_bytes / 1e9) / max(1e-6, med_h2d / 1000.0), 2),
            }
        )
        print(
            f"[pcie] {label} L={kv_len:4d} ({mb:6.1f} MiB): D2H={med_d2h:6.2f}ms "
            f"H2D={med_h2d:6.2f}ms RT={med_rt:6.2f}ms ({rows[-1]['h2d_gbps']:.1f} GB/s)",
            flush=True,
        )
        del gpu_buf, cpu_buf
        torch.cuda.empty_cache()
    return rows


async def _bench_prefill_curve(
    model: str,
    kv_lengths: list[int],
    dtype: str,
    gpu_memory_utilization: float,
    max_model_len: int,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    field_names = {f.name for f in dataclasses.fields(AsyncEngineArgs)}
    kwargs: dict[str, Any] = {
        "model": model,
        "dtype": dtype,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "max_num_seqs": 16,
        "max_num_batched_tokens": max(2048, max(kv_lengths) + 64),
        "enable_prefix_caching": False,
        "enforce_eager": False,
        "async_scheduling": False,
    }
    kwargs = {k: v for k, v in kwargs.items() if k in field_names}
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**kwargs))

    vocab_ids = list(range(1000, 10000))
    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    for w_len in (128, 512, 1024):
        async for _ in engine.generate(
            {"prompt_token_ids": [vocab_ids[j % len(vocab_ids)] for j in range(w_len)]},
            sp_warm,
            request_id=f"warm-{w_len}",
        ):
            pass

    rows: list[dict[str, Any]] = []
    for kv_len in kv_lengths:
        if kv_len + 8 > max_model_len:
            continue
        p_ids = [vocab_ids[(4099 + j * 19 + kv_len) % len(vocab_ids)] for j in range(kv_len)]
        sp = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
        durs: list[float] = []
        for rep in range(5):
            t0 = time.perf_counter()
            ttft = None
            async for out in engine.generate({"prompt_token_ids": p_ids}, sp, request_id=f"pf-{kv_len}-{rep}"):
                if ttft is None and len(out.outputs[0].token_ids) >= 1:
                    ttft = time.perf_counter() - t0
            if ttft is not None:
                durs.append(ttft * 1000.0)
        if durs:
            med = statistics.median(durs)
            rows.append(
                {
                    "model": model,
                    "kv_len": kv_len,
                    "median_prefill_ms": round(med, 3),
                    "samples_ms": [round(x, 3) for x in durs],
                }
            )
            print(f"[prefill] {model} L={kv_len:4d}: {med:7.2f} ms", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pcie", "prefill"), required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--kv-lengths", default="128,256,512,1024,2048,4096")
    parser.add_argument("--bytes-per-token", type=int, default=114688)
    parser.add_argument("--label", default="qwen3_0_6b_1_7b")
    parser.add_argument("--dtype", default="half")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=4200)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ls = [int(x) for x in args.kv_lengths.split(",") if x.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "pcie":
        import torch

        assert torch.cuda.is_available(), "CUDA GPU required for PCIe KV transfer benchmark"
        data = {
            "gpu": torch.cuda.get_device_name(0),
            "label": args.label,
            "bytes_per_token": args.bytes_per_token,
            "rows": _bench_pcie_kv_transfer(ls, args.bytes_per_token, args.label),
        }
    else:
        data = {
            "model": args.model,
            "dtype": args.dtype,
            "rows": asyncio.run(
                _bench_prefill_curve(
                    args.model, ls, args.dtype, args.gpu_memory_utilization, args.max_model_len
                )
            ),
        }
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
