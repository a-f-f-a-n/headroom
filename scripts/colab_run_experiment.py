"""CLI runner for a single real-GPU vLLM experiment inside Colab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

for candidate in ("/content/headroom", "."):
    if Path(candidate, "headroom").is_dir() and candidate not in sys.path:
        sys.path.insert(0, candidate)


def main() -> None:
    from headroom.engine.vllm_runner import WORKLOAD_MODES, VLLMRunConfig, run_vllm_baseline

    parser = argparse.ArgumentParser(description="Run a single Headroom vLLM experiment.")
    parser.add_argument("--config", default=None, help="Optional JSON config file.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--workload-mode", choices=WORKLOAD_MODES, default=None)
    parser.add_argument("--policy-label", default=None)
    parser.add_argument("--scheduler-cls", default=None)
    parser.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--num-prompts", type=int, default=None)
    parser.add_argument("--arrival-rate-rps", type=float, default=None)
    parser.add_argument("--max-tokens-reasoning", type=int, default=None)
    parser.add_argument("--max-tokens-long-context", type=int, default=None)
    parser.add_argument("--kv-offloading-size", type=float, default=None)
    parser.add_argument("--kv-offloading-backend", default=None)
    parser.add_argument("--kv-transfer-config-json", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--trace-path", default=None)
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--fixed-output-length", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    kwargs: dict = {}
    if args.config:
        kwargs = json.loads(Path(args.config).read_text(encoding="utf-8"))

    overrides = {
        "model": args.model,
        "dtype": args.dtype,
        "workload_mode": args.workload_mode,
        "policy_label": args.policy_label,
        "scheduler_cls": args.scheduler_cls,
        "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "num_prompts": args.num_prompts,
        "arrival_rate_rps": args.arrival_rate_rps,
        "max_tokens_reasoning": args.max_tokens_reasoning,
        "max_tokens_long_context": args.max_tokens_long_context,
        "kv_offloading_size": args.kv_offloading_size,
        "kv_offloading_backend": args.kv_offloading_backend,
        "seed": args.seed,
        "output_dir": args.output_dir,
        "trace_path": args.trace_path,
    }
    for k, v in overrides.items():
        if v is not None:
            kwargs[k] = v
    if args.kv_transfer_config_json:
        kwargs["kv_transfer_config"] = json.loads(args.kv_transfer_config_json)
    if args.disable_prefix_caching:
        kwargs["enable_prefix_caching"] = False
    if args.fixed_output_length:
        kwargs["fixed_output_length"] = True
    if args.enforce_eager:
        kwargs["enforce_eager"] = True

    cfg = VLLMRunConfig(**kwargs)
    print(
        f"[headroom] model={cfg.model} dtype={cfg.dtype} mode={cfg.workload_mode} policy={cfg.policy_label} "
        f"sched={cfg.scheduler_cls} kv_bytes={cfg.kv_cache_memory_bytes} eager={cfg.enforce_eager} "
        f"out={cfg.output_dir}",
        flush=True,
    )
    res = run_vllm_baseline(cfg)
    print(json.dumps(res["metrics"], indent=2), flush=True)
    print(json.dumps(res["gpu"], indent=2), flush=True)
    print(json.dumps(res["trace"], indent=2), flush=True)


if __name__ == "__main__":
    main()
