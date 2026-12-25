"""Self-contained Colab GPU baseline runner using unmodified vLLM on Qwen3-0.6B/1.7B.

Designed to be executed via `colab exec -s <session> -f scripts/colab_baseline.py`
after installing vLLM (`colab install -s <session> vllm transformers`) and uploading
the `headroom` package tarball or repository files.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Allow running from /content/headroom when uploaded
for candidate in ("/content/headroom", "."):
    if Path(candidate, "headroom").is_dir() and candidate not in sys.path:
        sys.path.insert(0, candidate)

def main() -> None:
    from headroom.engine.vllm_runner import VLLMRunConfig, run_vllm_baseline

    model = os.environ.get("HEADROOM_MODEL", "Qwen/Qwen3-0.6B")
    num_prompts = int(os.environ.get("HEADROOM_NUM_PROMPTS", "24"))
    arrival_rate = float(os.environ.get("HEADROOM_ARRIVAL_RATE", "1.5"))
    out_dir = os.environ.get(
        "HEADROOM_OUT_DIR",
        f"/content/headroom_baseline_{model.split('/')[-1].lower().replace('-', '_')}",
    )

    cfg = VLLMRunConfig(
        model=model,
        gpu_memory_utilization=float(os.environ.get("HEADROOM_GPU_MEM_UTIL", "0.80")),
        max_model_len=int(os.environ.get("HEADROOM_MAX_MODEL_LEN", "2048")),
        max_num_seqs=int(os.environ.get("HEADROOM_MAX_NUM_SEQS", "32")),
        max_num_batched_tokens=int(os.environ.get("HEADROOM_MAX_BATCHED_TOKENS", "2048")),
        num_prompts=num_prompts,
        arrival_rate_rps=arrival_rate,
        output_dir=out_dir,
    )
    print(f"[headroom] Running unmodified vLLM baseline: {cfg.model} -> {out_dir}", flush=True)
    result = run_vllm_baseline(cfg)
    print(json.dumps(result["metrics"], indent=2), flush=True)
    print(json.dumps(result["gpu"], indent=2), flush=True)


if __name__ == "__main__":
    main()
