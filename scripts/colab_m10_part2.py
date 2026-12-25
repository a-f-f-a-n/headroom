"""M10 Part 2: Non-stationary regime_shift (0.6B) + Qwen3-4B natural memory pressure."""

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
        "--model", spec["model"],
        "--dtype", spec["dtype"],
        "--workload-mode", spec["workload_mode"],
        "--policy-label", spec["policy"],
        "--scheduler-cls", SCHED_CLS,
        "--gpu-memory-utilization", str(spec["gpu_memory_utilization"]),
        "--max-num-seqs", str(spec["max_num_seqs"]),
        "--max-model-len", str(spec["max_model_len"]),
        "--max-tokens-reasoning", str(spec.get("max_tokens_reasoning", 768)),
        "--max-tokens-long-context", str(spec.get("max_tokens_long_context", 256)),
        "--num-prompts", str(spec["num_prompts"]),
        "--arrival-rate-rps", str(spec["arrival_rate_rps"]),
        "--seed", str(spec["seed"]),
        "--output-dir", str(out_dir),
        "--trace-path", str(trace_path),
    ]
    if spec.get("kv_bytes") is not None:
        cmd.extend(["--kv-cache-memory-bytes", str(spec["kv_bytes"])])
    if spec.get("enforce_eager"):
        cmd.append("--enforce-eager")
    if spec.get("disable_prefix_caching"):
        cmd.append("--disable-prefix-caching")

    print(f"\n=== {spec['run_id']} ===", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    dur = round(time.time() - t0, 2)
    if proc.returncode != 0 or not summary_file.exists():
        tail = (proc.stderr or proc.stdout or "")[-2500:]
        (out_dir / "error.log").write_text(tail, encoding="utf-8")
        print(f"  -> FAILED ({dur}s) rc={proc.returncode}\n{tail[-600:]}", flush=True)
        return {"run_id": spec["run_id"], "status": "failed", "returncode": proc.returncode, "duration_s": dur, "error_tail": tail[-600:]}

    meta = json.loads(summary_file.read_text(encoding="utf-8"))
    m = meta["metrics"]
    print(
        f"  -> OK ({dur}s) SLO={m['slo_attainment_rate']:.3f} goodput={m['slo_goodput_tok_per_s']:.1f} "
        f"ttft_p95={m['ttft_p95_s']:.2f}s preempts={m['total_preemptions']} peak_kv={m['peak_kv_occupancy']}",
        flush=True,
    )
    return {
        "run_id": spec["run_id"],
        "status": "ok",
        "duration_s": dur,
        "model": spec["model"],
        "policy": spec["policy"],
        "enforce_eager": spec.get("enforce_eager", False),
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
    parser.add_argument("--stage", choices=("m10c", "m10d", "all"), default="all")
    parser.add_argument("--num-prompts-4b", type=int, default=20)
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.stage in ("m10c", "all"):
        rows_c = []
        for pol in ("fcfs_instrumented", "nested_wait", "headroom_adaptive_v2"):
            rows_c.append(
                _run_one(
                    {
                        "run_id": f"m10c_regime_06b__{pol}__s42",
                        "model": "Qwen/Qwen3-0.6B",
                        "dtype": args.dtype,
                        "workload_mode": "regime_shift",
                        "policy": pol,
                        "gpu_memory_utilization": 0.80,
                        "kv_bytes": args.kv_bytes,
                        "max_num_seqs": 24,
                        "max_model_len": 2048,
                        "num_prompts": 36,
                        "arrival_rate_rps": 1.8,
                        "seed": 42,
                        "disable_prefix_caching": True,
                    },
                    out_root,
                )
            )
        (out_root / "m10c_summary.json").write_text(json.dumps({"runs": rows_c}, indent=2), encoding="utf-8")

    if args.stage in ("m10d", "all"):
        # Probe natural Qwen3-4B KV pool size with NO kv_cache_memory_bytes cap.
        chosen_util = 0.88
        chosen_eager = False
        probe_out = out_root / "probe_4b"
        probe_out.mkdir(parents=True, exist_ok=True)
        probe_trace = probe_out / "trace.jsonl"
        for util, eager in ((0.88, False), (0.85, False), (0.85, True)):
            print(f"\n=== Probing Qwen3-4B (util={util}, eager={eager}) ===", flush=True)
            env = os.environ.copy()
            env["PYTHONPATH"] = "/content/headroom"
            env["HEADROOM_VLLM_POLICY"] = "fcfs_instrumented"
            env["HEADROOM_VLLM_TRACE_PATH"] = str(probe_trace)
            if probe_trace.exists():
                probe_trace.unlink()
            cmd = [
                sys.executable,
                "/content/headroom/scripts/colab_run_experiment.py",
                "--model", "Qwen/Qwen3-4B",
                "--dtype", args.dtype,
                "--workload-mode", "natural_4b_pressure",
                "--policy-label", "fcfs_instrumented",
                "--scheduler-cls", SCHED_CLS,
                "--gpu-memory-utilization", str(util),
                "--max-num-seqs", "32",
                "--max-model-len", "4096",
                "--num-prompts", "1",
                "--arrival-rate-rps", "1.0",
                "--seed", "42",
                "--output-dir", str(probe_out),
                "--trace-path", str(probe_trace),
                "--disable-prefix-caching",
            ]
            if eager:
                cmd.append("--enforce-eager")
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and probe_trace.exists():
                chosen_util = util
                chosen_eager = eager
                init_line = next((ln for ln in probe_trace.read_text(encoding="utf-8").splitlines() if '"event": "init"' in ln), "{}")
                print(f"  -> Probe OK: {init_line}", flush=True)
                (out_root / "probe_4b_info.json").write_text(
                    json.dumps({"util": util, "eager": eager, "init": json.loads(init_line)}, indent=2),
                    encoding="utf-8",
                )
                break
            print(f"  -> Probe FAILED rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}", flush=True)
        else:
            (out_root / "m10d_summary.json").write_text(
                json.dumps({"status": "probe_failed", "runs": []}, indent=2), encoding="utf-8"
            )
            return

        rows_d = []
        for pol in ("fcfs_instrumented", "nested_wait", "headroom_adaptive_v2"):
            rows_d.append(
                _run_one(
                    {
                        "run_id": f"m10d_nat4b__{pol}__s42",
                        "model": "Qwen/Qwen3-4B",
                        "dtype": args.dtype,
                        "workload_mode": "natural_4b_pressure",
                        "policy": pol,
                        "gpu_memory_utilization": chosen_util,
                        "kv_bytes": None,  # NATURAL KV pool, NO artificial cap!
                        "enforce_eager": chosen_eager,
                        "max_num_seqs": 32,
                        "max_model_len": 4096,
                        "max_tokens_reasoning": 768,
                        "max_tokens_long_context": 288,
                        "num_prompts": args.num_prompts_4b,
                        "arrival_rate_rps": 1.6,
                        "seed": 42,
                        "disable_prefix_caching": True,
                    },
                    out_root,
                )
            )
        (out_root / "m10d_summary.json").write_text(json.dumps({"util": chosen_util, "eager": chosen_eager, "runs": rows_d}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
