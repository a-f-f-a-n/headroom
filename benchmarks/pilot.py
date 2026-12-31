"""One fresh GPU process per policy. Never allocates a remote runtime."""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.quality.tokenizer_check import validate
from headroom.engine.policy_config import ADMISSION_MODES
from headroom.engine.vllm_runner import (
    WORKLOAD_MODES,
    VLLMRunConfig,
    _build_prompts,
    run_vllm_baseline,
)
from headroom.engine.vllm_scheduler import SUPPORTED_VLLM_POLICIES
from headroom.metrics.collector import load_records_jsonl


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def compare(left, right):
    def load(directory):
        rows = load_records_jsonl(directory / "records.jsonl")
        index = {
            r.request_id: (
                r.metadata["output_ids"],
                r.metadata["finish_reason"],
                r.metadata["answer_tokens"],
            )
            for r in rows
        }
        if not index or len(index) != len(rows):
            raise ValueError("Missing or duplicate records")
        return index

    def controls(directory):
        d = json.loads((directory / "manifest.json").read_text())
        d["config"]["admission_mode"] = d.get("admission_mode", "hard")
        for k in ("scheduler_cls", "policy_label", "trace_path", "output_dir"):
            d["config"].pop(k, None)
        return {
            k: d[k]
            for k in ("prompts", "config", "gpu", "packages", "revision", "commit", "template")
        }

    if controls(left) != controls(right):
        raise ValueError("Different inputs or runtime")
    a, b = load(left), load(right)
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["0.6B", "1.7B", "4B"], default="0.6B")
    parser.add_argument(
        "--policy", choices=["fcfs", "priority", *SUPPORTED_VLLM_POLICIES], default="fcfs"
    )
    parser.add_argument("--workload", choices=WORKLOAD_MODES, default="heterogeneous")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=float, default=1.5)
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--seqs", type=int, default=32)
    parser.add_argument("--interactive", type=int, default=96)
    parser.add_argument("--reasoning", type=int, default=3072)
    parser.add_argument("--invariant", action="store_true")
    parser.add_argument("--admission-mode", choices=ADMISSION_MODES, default="hard")
    parser.add_argument("--async-scheduling", action="store_true")
    parser.add_argument("--isolated", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--adaptive-thinking", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--kv-mib", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", help="Override the pinned HF commit for model and tokenizer")
    from headroom.engine.phase_guard import MODES
    parser.add_argument("--phase-variant", choices=MODES)
    parser.add_argument("--calibrate", action="store_true")
    a = parser.parse_args()
    if a.admission_mode != "hard" and a.policy != "guarded_v4_table":
        parser.error("Admission experiments require calibrated v4")
    if a.async_scheduling and a.policy not in (
        "fcfs",
        "fcfs_instrumented",
        "headroom_adaptive_v2",
        "guarded_v4_table",
    ):
        parser.error("Overlap requires FCFS, v2 or calibrated v4.")
    import re

    model = "Qwen/Qwen3-" + a.model
    if a.revision is None:
        a.revision = json.loads(Path("configs/qwen3_revisions.json").read_text())[model]
    if not re.fullmatch("[0-9a-f]{40}", a.revision):
        parser.error("Use a full model SHA")
    if a.invariant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    import vllm
    from transformers import AutoTokenizer

    if vllm.__version__ != "0.35.0":
        raise RuntimeError("Expected vllm 0.35.0")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=a.revision)
    delimiter = validate(tokenizer)
    a.output.mkdir(parents=True, exist_ok=False)
    os.environ.pop("HEADROOM_STEP_PROFILE", None)
    os.environ.pop("HEADROOM_V4_PHASE", None)
    if a.phase_variant:
        if not a.async_scheduling or a.policy != "guarded_v4_table":
            parser.error("Phase pacing requires async guarded_v4_table")
        if not a.calibrate:
            if a.model != "0.6B" or "T4" not in command("nvidia-smi", "--query-gpu=name", "--format=csv"):
                parser.error("Use --calibrate outside the archived T4 0.6B setup")
            os.environ["HEADROOM_STEP_PROFILE"] = str(Path("headroom/engine/t4_phase.json").resolve())
        os.environ["HEADROOM_V4_PHASE"] = a.phase_variant
    if a.calibrate:
        if not a.async_scheduling or a.policy != "guarded_v4_table":
            parser.error("Calibration requires async calibrated v4")
        from benchmarks.device_profile import profile

        profile(a.output, a.model, phase=bool(a.phase_variant))
        os.environ["HEADROOM_STEP_PROFILE"] = str(a.output.resolve() / "profile.json")
    trace = None
    scheduler = None
    if a.policy not in ("fcfs", "priority"):
        trace = str(a.output.resolve() / "trace.jsonl")
        scheduler = (
            "headroom.engine.async_scheduler.HeadroomAsyncScheduler"
            if a.async_scheduling
            else "headroom.engine.vllm_scheduler.HeadroomVLLMScheduler"
        )
        os.environ.update(
            HEADROOM_VLLM_POLICY=a.policy,
            HEADROOM_ADMISSION_MODE=a.admission_mode,
            HEADROOM_VLLM_TRACE_PATH=trace,
            HEADROOM_VLLM_THINK_END_TOKEN_ID=str(delimiter),
            HEADROOM_VLLM_TRACE_INTERVAL="1",
        )
    cfg = VLLMRunConfig(
        model=model,
        revision=a.revision,
        dtype="float16",
        max_model_len=a.context,
        max_tokens_reasoning=a.reasoning,
        max_tokens_interactive=a.interactive,
        max_num_seqs=a.seqs,
        isolated=a.isolated,
        profile=a.profile,
        adaptive_thinking=a.adaptive_thinking,
        fixed_output_length=a.fixed,
        policy_label=a.policy,
        workload_mode=a.workload,
        num_prompts=a.requests,
        seed=a.seed,
        arrival_rate_rps=a.rate,
        trace_path=trace,
        scheduler_cls=scheduler,
        async_scheduling=a.async_scheduling,
        output_dir=str(a.output),
        kv_cache_memory_bytes=a.kv_mib * 1024**2 if a.kv_mib else None,
    )
    prompts = _build_prompts(cfg)
    for item in prompts:
        if "prompt_token_ids" in item:
            if len(item["prompt_token_ids"]) + item["max_tokens"] > cfg.max_model_len:
                raise ValueError("Trace exceeds context")
            continue
        prompt = tokenizer.apply_chat_template(
            [dict(role="user", content=item["prompt"])],
            add_generation_prompt=True,
            enable_thinking=item["enable_thinking"],
            tokenize=False,
        )
        if (
            len(tokenizer.encode(prompt, add_special_tokens=False)) + item["max_tokens"]
            > cfg.max_model_len
        ):
            raise ValueError("Prompt exceeds context")
    manifest = dict(
        admission_mode=a.admission_mode,
        phase_variant=a.phase_variant,
        calibrated_profile=a.calibrate or bool(a.phase_variant),
        batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT", "0"),
        commit=os.environ.get("HEADROOM_ARCHIVE_COMMIT") or command("git", "rev-parse", "HEAD"),
        revision=a.revision,
        gpu=command("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"),
        packages=command(sys.executable, "-m", "pip", "list", "--format=json"),
        template=tokenizer.chat_template,
        prompts=prompts,
        config=cfg.to_dict(),
        started=datetime.now(UTC).isoformat(),
    )
    path = a.output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    summary = run_vllm_baseline(cfg)
    manifest.update(
        ended=datetime.now(UTC).isoformat(), artifacts=sorted(p.name for p in a.output.iterdir())
    )
    path.write_text(json.dumps(manifest, indent=2))
    rows = load_records_jsonl(a.output / "records.jsonl")
    if (
        len(rows) != a.requests
        or summary["metrics"]["num_failed"]
        or (
            scheduler
            and any(
                r.first_scheduled_time_s is None or "engine_admitted_s" not in r.metadata
                for r in rows
            )
        )
    ):
        raise RuntimeError("Incomplete GPU pilot or missing instrumentation")
    print(summary["metrics"])


if __name__ == "__main__":
    main()
