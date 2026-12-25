"""Run M9 real-GPU validation of headroom_adaptive_v2 and verify cached_tokens fix."""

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


def _build_runs(out_root: str, kv_bytes: int, think_end_id: int) -> list[dict[str, Any]]:
    def mk(
        run_id: str,
        model: str,
        policy: str,
        seed: int,
        num_prompts: int,
        arrival_rate_rps: float,
    ) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "model": model,
            "workload_mode": "memory_constrained",
            "policy": policy,
            "scheduler_cls": SCHED_CLS,
            "seed": seed,
            "num_prompts": num_prompts,
            "arrival_rate_rps": arrival_rate_rps,
            "kv_cache_memory_bytes": kv_bytes,
            "max_num_seqs": 24,
            "max_model_len": 2048,
            "max_tokens_reasoning": 768,
            "out_dir": str(Path(out_root) / run_id),
            "think_end_id": think_end_id,
        }

    return [
        mk("w1_mc_06b__fcfs_instrumented__s42_fixedcache", "Qwen/Qwen3-0.6B", "fcfs_instrumented", 42, 32, 2.2),
        mk("w1_mc_06b__headroom_adaptive_v2__s42", "Qwen/Qwen3-0.6B", "headroom_adaptive_v2", 42, 32, 2.2),
        mk("w1_mc_06b__headroom_adaptive_v2__s43", "Qwen/Qwen3-0.6B", "headroom_adaptive_v2", 43, 32, 2.2),
        mk("w5_mc_17b__headroom_adaptive_v2__s42", "Qwen/Qwen3-1.7B", "headroom_adaptive_v2", 42, 24, 1.6),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="/content/headroom_m9")
    parser.add_argument("--kv-bytes", type=int, default=460_000_000)
    parser.add_argument("--think-end-id", type=int, default=151668)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    runs = _build_runs(args.out_root, args.kv_bytes, args.think_end_id)
    summary_rows: list[dict[str, Any]] = []
    t_all = time.time()

    for idx, spec in enumerate(runs, 1):
        out_dir = Path(spec["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_file = out_dir / "summary.json"
        trace_path = out_dir / "trace.jsonl"
        if args.skip_existing and summary_file.exists():
            meta = json.loads(summary_file.read_text(encoding="utf-8"))
            m = meta["metrics"]
            summary_rows.append(
                {
                    "run_id": spec["run_id"],
                    "status": "ok_cached",
                    "model": spec["model"],
                    "policy": spec["policy"],
                    "seed": spec["seed"],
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
            )
            print(f"\n=== [{idx}/{len(runs)}] {spec['run_id']} (skipped existing) ===", flush=True)
            continue

        if trace_path.exists():
            trace_path.unlink()

        env = os.environ.copy()
        env["PYTHONPATH"] = "/content/headroom"
        env["HEADROOM_VLLM_THINK_END_TOKEN_ID"] = str(spec["think_end_id"])
        env["HEADROOM_VLLM_POLICY"] = spec["policy"]
        env["HEADROOM_VLLM_TRACE_PATH"] = str(trace_path)

        cmd = [
            sys.executable,
            "/content/headroom/scripts/colab_run_experiment.py",
            "--model", spec["model"],
            "--workload-mode", spec["workload_mode"],
            "--policy-label", spec["policy"],
            "--scheduler-cls", spec["scheduler_cls"],
            "--kv-cache-memory-bytes", str(spec["kv_cache_memory_bytes"]),
            "--max-num-seqs", str(spec["max_num_seqs"]),
            "--max-model-len", str(spec["max_model_len"]),
            "--max-tokens-reasoning", str(spec["max_tokens_reasoning"]),
            "--num-prompts", str(spec["num_prompts"]),
            "--arrival-rate-rps", str(spec["arrival_rate_rps"]),
            "--seed", str(spec["seed"]),
            "--output-dir", str(out_dir),
            "--trace-path", str(trace_path),
        ]
        print(f"\n=== [{idx}/{len(runs)}] {spec['run_id']} ===", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, env=env, check=False)
        dur = round(time.time() - t0, 2)
        if proc.returncode != 0 or not summary_file.exists():
            row = {"run_id": spec["run_id"], "status": "failed", "returncode": proc.returncode, "duration_s": dur}
        else:
            meta = json.loads(summary_file.read_text(encoding="utf-8"))
            m = meta["metrics"]
            row = {
                "run_id": spec["run_id"],
                "status": "ok",
                "duration_s": dur,
                "model": spec["model"],
                "policy": spec["policy"],
                "seed": spec["seed"],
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
            print(
                f"  -> OK ({dur}s) SLO={m['slo_attainment_rate']:.3f} "
                f"goodput={m['slo_goodput_tok_per_s']:.1f} "
                f"preempts={m['total_preemptions']} cache_hit={m['prefix_cache_hit_ratio']:.3f}",
                flush=True,
            )
        summary_rows.append(row)

    payload = {
        "total_duration_s": round(time.time() - t_all, 2),
        "num_runs": len(runs),
        "runs": summary_rows,
    }
    (out_root / "m9_runs_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nCompleted {len(runs)} runs in {payload['total_duration_s']}s", flush=True)


if __name__ == "__main__":
    main()
