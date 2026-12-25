"""Orchestrate the controlled M6 real-GPU multi-policy validation matrix.

Each run executes inside a fresh ``python3`` subprocess so GPU VRAM is fully
released between runs and ``EngineCore`` reads each run's exact
``HEADROOM_VLLM_POLICY`` / ``HEADROOM_VLLM_TRACE_PATH`` environment variables.
"""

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


def _build_matrix(
    kv_bytes_06b: int,
    kv_bytes_17b: int,
    out_root: str,
    think_end_id: int = 151668,
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []

    def add(
        run_id: str,
        model: str,
        workload_mode: str,
        policy: str,
        seed: int,
        num_prompts: int,
        arrival_rate_rps: float,
        kv_bytes: int | None,
        max_num_seqs: int = 24,
        max_model_len: int = 2048,
        disable_prefix: bool = False,
        max_tokens_reasoning: int = 768,
    ) -> None:
        runs.append(
            {
                "run_id": run_id,
                "model": model,
                "workload_mode": workload_mode,
                "policy": policy,
                "scheduler_cls": None if policy == "vllm_default_fcfs" else SCHED_CLS,
                "seed": seed,
                "num_prompts": num_prompts,
                "arrival_rate_rps": arrival_rate_rps,
                "kv_cache_memory_bytes": kv_bytes,
                "max_num_seqs": max_num_seqs,
                "max_model_len": max_model_len,
                "max_tokens_reasoning": max_tokens_reasoning,
                "disable_prefix_caching": disable_prefix,
                "out_dir": str(Path(out_root) / run_id),
                "think_end_id": think_end_id,
            }
        )

    # W1: memory_constrained, Qwen3-0.6B, seeds 42 & 43
    for seed in (42, 43):
        if seed == 42:
            add(f"w1_mc_06b__vllm_default_fcfs__s{seed}", "Qwen/Qwen3-0.6B", "memory_constrained", "vllm_default_fcfs", seed, 32, 2.2, kv_bytes_06b)
        for pol in ("fcfs_instrumented", "nested_wait", "pascal_phase", "headroom_adaptive"):
            add(f"w1_mc_06b__{pol}__s{seed}", "Qwen/Qwen3-0.6B", "memory_constrained", pol, seed, 32, 2.2, kv_bytes_06b)

    # W2: bursty, Qwen3-0.6B, seeds 42 & 43
    for seed in (42, 43):
        for pol in ("fcfs_instrumented", "nested_wait", "pascal_phase", "headroom_adaptive"):
            add(f"w2_bursty_06b__{pol}__s{seed}", "Qwen/Qwen3-0.6B", "bursty", pol, seed, 32, 1.8, kv_bytes_06b)

    # W3: shared_prefix, Qwen3-0.6B, seed 42 (prefix caching ON)
    for pol in ("fcfs_instrumented", "headroom_adaptive"):
        add(f"w3_prefix_06b__{pol}__s42", "Qwen/Qwen3-0.6B", "shared_prefix", pol, 42, 28, 2.0, kv_bytes_06b, disable_prefix=False)

    # W4: low_load, Qwen3-0.6B, seed 42 (ample KV, honest negative-result check)
    for pol in ("vllm_default_fcfs", "fcfs_instrumented", "nested_wait", "headroom_adaptive"):
        add(f"w4_low_06b__{pol}__s42", "Qwen/Qwen3-0.6B", "low_load", pol, 42, 20, 0.7, None)

    # W5: memory_constrained, Qwen3-1.7B, seed 42
    for pol in ("vllm_default_fcfs", "fcfs_instrumented", "nested_wait", "headroom_adaptive"):
        add(f"w5_mc_17b__{pol}__s42", "Qwen/Qwen3-1.7B", "memory_constrained", pol, 42, 24, 1.6, kv_bytes_17b)

    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M6 real-GPU validation matrix.")
    parser.add_argument("--out-root", default="/content/headroom_m6")
    parser.add_argument("--kv-bytes-06b", type=int, required=True)
    parser.add_argument("--kv-bytes-17b", type=int, required=True)
    parser.add_argument("--think-end-id", type=int, default=151668)
    parser.add_argument("--only-prefix", default=None, help="Optional run_id prefix filter (e.g. w1_)")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    runs = _build_matrix(args.kv_bytes_06b, args.kv_bytes_17b, args.out_root, args.think_end_id)
    if args.only_prefix:
        runs = [r for r in runs if r["run_id"].startswith(args.only_prefix)]

    summary_rows: list[dict[str, Any]] = []
    t_all = time.time()

    for idx, spec in enumerate(runs, 1):
        out_dir = Path(spec["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        trace_path = out_dir / "trace.jsonl"
        if trace_path.exists():
            trace_path.unlink()

        env = os.environ.copy()
        env["PYTHONPATH"] = "/content/headroom"
        env["HEADROOM_VLLM_THINK_END_TOKEN_ID"] = str(spec["think_end_id"])
        if spec["scheduler_cls"]:
            env["HEADROOM_VLLM_POLICY"] = spec["policy"]
            env["HEADROOM_VLLM_TRACE_PATH"] = str(trace_path)
        else:
            env.pop("HEADROOM_VLLM_POLICY", None)
            env.pop("HEADROOM_VLLM_TRACE_PATH", None)

        cmd = [
            sys.executable,
            "/content/headroom/scripts/colab_run_experiment.py",
            "--model", spec["model"],
            "--workload-mode", spec["workload_mode"],
            "--policy-label", spec["policy"],
            "--num-prompts", str(spec["num_prompts"]),
            "--arrival-rate-rps", str(spec["arrival_rate_rps"]),
            "--max-num-seqs", str(spec["max_num_seqs"]),
            "--max-model-len", str(spec["max_model_len"]),
            "--max-tokens-reasoning", str(spec["max_tokens_reasoning"]),
            "--seed", str(spec["seed"]),
            "--output-dir", str(out_dir),
        ]
        if spec["scheduler_cls"]:
            cmd.extend(["--scheduler-cls", spec["scheduler_cls"], "--trace-path", str(trace_path)])
        if spec["kv_cache_memory_bytes"] is not None:
            cmd.extend(["--kv-cache-memory-bytes", str(spec["kv_cache_memory_bytes"])])
        if spec["disable_prefix_caching"]:
            cmd.append("--disable-prefix-caching")

        print(f"\n[{idx}/{len(runs)}] START {spec['run_id']}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        dur = round(time.time() - t0, 2)
        (out_dir / "stdout_stderr.log").write_text(
            proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8"
        )

        row: dict[str, Any] = {
            "run_id": spec["run_id"],
            "model": spec["model"],
            "workload_mode": spec["workload_mode"],
            "policy": spec["policy"],
            "seed": spec["seed"],
            "duration_s": dur,
            "returncode": proc.returncode,
        }
        sum_file = out_dir / "summary.json"
        if proc.returncode == 0 and sum_file.exists():
            data = json.loads(sum_file.read_text(encoding="utf-8"))
            m = data["metrics"]
            row.update(
                {
                    "slo_attainment_rate": m["slo_attainment_rate"],
                    "ttft_p95_s": m["ttft_p95_s"],
                    "ttfat_p95_s": m["ttfat_p95_s"],
                    "e2e_p95_s": m["e2e_p95_s"],
                    "output_tok_per_s": m["output_tok_per_s"],
                    "slo_goodput_tok_per_s": m["slo_goodput_tok_per_s"],
                    "total_preemptions": m["total_preemptions"],
                    "recomputed_tokens_total": m["recomputed_tokens_total"],
                    "class_jain_fairness": m["class_jain_fairness"],
                    "peak_kv_occupancy": m["peak_kv_occupancy"],
                }
            )
            print(
                f"[{idx}/{len(runs)}] OK {spec['run_id']} ({dur}s) "
                f"slo={m['slo_attainment_rate']*100:.1f}% goodput={m['slo_goodput_tok_per_s']:.1f} "
                f"preempts={m['total_preemptions']}",
                flush=True,
            )
        else:
            print(f"[{idx}/{len(runs)}] FAIL {spec['run_id']} (rc={proc.returncode}, {dur}s)", flush=True)
            print(proc.stderr[-800:], flush=True)
        summary_rows.append(row)

    payload = {
        "total_duration_s": round(time.time() - t_all, 2),
        "kv_bytes_06b": args.kv_bytes_06b,
        "kv_bytes_17b": args.kv_bytes_17b,
        "runs": summary_rows,
    }
    (out_root / "matrix_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nFinished {len(summary_rows)} runs in {payload['total_duration_s']}s", flush=True)


if __name__ == "__main__":
    main()
