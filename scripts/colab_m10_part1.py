"""M10 Part 1: Diverse zero-cache-hit 0.6B matrix + PCIe/prefill offloading crossover."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCHED_CLS = "headroom.engine.vllm_scheduler.HeadroomVLLMScheduler"


def _run_one(spec: dict[str, Any], out_root: Path) -> dict[str, Any]:
    out_dir = out_root / spec["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / "summary.json"
    trace_path = out_dir / "trace.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    env = os.environ.copy()
    env["PYTHONPATH"] = "/content/headroom"
    env["HEADROOM_VLLM_THINK_END_TOKEN_ID"] = "151668"
    env["HEADROOM_VLLM_POLICY"] = spec["policy"]
    env["HEADROOM_VLLM_TRACE_PATH"] = str(trace_path)

    cmd = [
        sys.executable,
        "/content/headroom/scripts/colab_run_experiment.py",
        "--model", spec.get("model", "Qwen/Qwen3-0.6B"),
        "--dtype", spec.get("dtype", "half"),
        "--workload-mode", spec["workload_mode"],
        "--policy-label", spec["label"],
        "--scheduler-cls", SCHED_CLS,
        "--kv-cache-memory-bytes", str(spec["kv_bytes"]),
        "--max-num-seqs", "24",
        "--max-model-len", "2048",
        "--max-tokens-reasoning", "768",
        "--num-prompts", str(spec["num_prompts"]),
        "--arrival-rate-rps", str(spec["arrival_rate_rps"]),
        "--seed", str(spec["seed"]),
        "--output-dir", str(out_dir),
        "--trace-path", str(trace_path),
    ]
    if spec.get("disable_prefix_caching"):
        cmd.append("--disable-prefix-caching")
    if spec.get("kv_offloading_size") is not None:
        cmd.extend(["--kv-offloading-size", str(spec["kv_offloading_size"])])
    if spec.get("kv_offloading_backend"):
        cmd.extend(["--kv-offloading-backend", str(spec["kv_offloading_backend"])])

    print(f"\n=== {spec['run_id']} ===", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    dur = round(time.time() - t0, 2)
    if proc.returncode != 0 or not summary_file.exists():
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        (out_dir / "error.log").write_text(tail, encoding="utf-8")
        print(f"  -> FAILED ({dur}s) rc={proc.returncode}\n{tail[-500:]}", flush=True)
        return {"run_id": spec["run_id"], "status": "failed", "returncode": proc.returncode, "duration_s": dur, "error_tail": tail[-600:]}

    m = json.loads(summary_file.read_text(encoding="utf-8"))["metrics"]
    print(
        f"  -> OK ({dur}s) SLO={m['slo_attainment_rate']:.3f} goodput={m['slo_goodput_tok_per_s']:.1f} "
        f"preempts={m['total_preemptions']} cache_hit={m['prefix_cache_hit_ratio']:.3f}",
        flush=True,
    )
    return {
        "run_id": spec["run_id"],
        "status": "ok",
        "duration_s": dur,
        "policy": spec["label"],
        "prefix_caching": not spec.get("disable_prefix_caching", False),
        "kv_offloading_size": spec.get("kv_offloading_size"),
        "slo_attainment_rate": m["slo_attainment_rate"],
        "slo_goodput_tok_per_s": m["slo_goodput_tok_per_s"],
        "output_tok_per_s": m["output_tok_per_s"],
        "ttft_p95_s": m["ttft_p95_s"],
        "e2e_p50_s": m["e2e_p50_s"],
        "e2e_p95_s": m["e2e_p95_s"],
        "total_preemptions": m["total_preemptions"],
        "recomputed_tokens_total": m["recomputed_tokens_total"],
        "prefix_cache_hit_ratio": m["prefix_cache_hit_ratio"],
        "class_jain_fairness": m["class_jain_fairness"],
        "peak_kv_occupancy": m["peak_kv_occupancy"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="/content/headroom_m10")
    parser.add_argument("--kv-bytes", type=int, default=460_000_000)
    parser.add_argument("--dtype", default="half")
    parser.add_argument("--stage", choices=("m10a", "m10b", "all"), default="all")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/content/headroom"

    if args.stage in ("m10a", "all"):
        specs = []
        for pol in ("fcfs_instrumented", "nested_wait", "pascal_phase", "headroom_adaptive_v2"):
            specs.append(
                {
                    "run_id": f"m10a_div_nocache__{pol}__s42",
                    "workload_mode": "diverse_memory_constrained",
                    "policy": pol,
                    "label": pol,
                    "seed": 42,
                    "num_prompts": 28,
                    "arrival_rate_rps": 1.8,
                    "kv_bytes": args.kv_bytes,
                    "dtype": args.dtype,
                    "disable_prefix_caching": True,
                }
            )
        for pol in ("fcfs_instrumented", "headroom_adaptive_v2"):
            specs.append(
                {
                    "run_id": f"m10a_div_cacheon__{pol}__s42",
                    "workload_mode": "diverse_memory_constrained",
                    "policy": pol,
                    "label": pol,
                    "seed": 42,
                    "num_prompts": 28,
                    "arrival_rate_rps": 1.8,
                    "kv_bytes": args.kv_bytes,
                    "dtype": args.dtype,
                    "disable_prefix_caching": False,
                }
            )
        rows = [_run_one(s, out_root) for s in specs]
        (out_root / "m10a_summary.json").write_text(json.dumps({"runs": rows}, indent=2), encoding="utf-8")

    if args.stage in ("m10b", "all"):
        # 1. PCIe D2H+H2D transfer microbenchmarks for 0.6B/1.7B (112 KiB/tok) & 4B (144 KiB/tok)
        cmds = [
            [
                sys.executable, "/content/headroom/scripts/colab_offload_crossover.py",
                "--mode", "pcie", "--bytes-per-token", "114688", "--label", "qwen3_0_6b_1_7b",
                "--kv-lengths", "128,256,512,1024,2048,4096",
                "--out", str(out_root / "pcie_06b_17b.json"),
            ],
            [
                sys.executable, "/content/headroom/scripts/colab_offload_crossover.py",
                "--mode", "pcie", "--bytes-per-token", "147456", "--label", "qwen3_4b",
                "--kv-lengths", "128,256,512,1024,2048,4096",
                "--out", str(out_root / "pcie_4b.json"),
            ],
            [
                sys.executable, "/content/headroom/scripts/colab_offload_crossover.py",
                "--mode", "prefill", "--model", "Qwen/Qwen3-0.6B", "--dtype", args.dtype,
                "--kv-lengths", "128,256,512,1024,2048,4096", "--max-model-len", "4200",
                "--out", str(out_root / "prefill_06b.json"),
            ],
            [
                sys.executable, "/content/headroom/scripts/colab_offload_crossover.py",
                "--mode", "prefill", "--model", "Qwen/Qwen3-1.7B", "--dtype", args.dtype,
                "--kv-lengths", "128,256,512,1024,2048,4096", "--max-model-len", "4200",
                "--out", str(out_root / "prefill_17b.json"),
            ],
        ]
        for c in cmds:
            print(f"\n=== Running: {' '.join(c[2:])} ===", flush=True)
            subprocess.run(c, env=env, check=True)

        # 2. End-to-end native vLLM 0.35.0 CPU KV offloading test (fail-soft if incompatible on T4)
        off_specs = [
            {
                "run_id": "m10b_offload__fcfs_instrumented__s42",
                "workload_mode": "diverse_memory_constrained",
                "policy": "fcfs_instrumented",
                "label": "fcfs_offload",
                "seed": 42,
                "num_prompts": 28,
                "arrival_rate_rps": 1.8,
                "kv_bytes": args.kv_bytes,
                "dtype": args.dtype,
                "disable_prefix_caching": True,
                "kv_offloading_size": 4.0,
                "kv_offloading_backend": "native",
            },
            {
                "run_id": "m10b_offload__pascal_phase__s42",
                "workload_mode": "diverse_memory_constrained",
                "policy": "pascal_phase",
                "label": "pascal_phase_offload",
                "seed": 42,
                "num_prompts": 28,
                "arrival_rate_rps": 1.8,
                "kv_bytes": args.kv_bytes,
                "dtype": args.dtype,
                "disable_prefix_caching": True,
                "kv_offloading_size": 4.0,
                "kv_offloading_backend": "native",
            },
        ]
        off_rows = [_run_one(s, out_root) for s in off_specs]
        (out_root / "offload_native_status.json").write_text(json.dumps({"runs": off_rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
