"""Minimal Colab GPU environment validation & smoke test for Headroom (budget <= 5 CU)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path


def main() -> None:
    t0 = time.time()
    out_dir = Path("/content/headroom_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)

    info: dict = {
        "python": platform.python_version(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": None,
        "torch": None,
        "vllm": None,
        "smoke_output": None,
    }

    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        info["gpu"] = smi
    except Exception as exc:
        info["gpu_error"] = str(exc)

    try:
        import torch

        info["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        }
    except Exception as exc:
        info["torch_error"] = str(exc)

    try:
        import vllm

        info["vllm"] = getattr(vllm, "__version__", "installed")
    except ImportError:
        info["vllm"] = "not_installed"

    info["elapsed_s"] = round(time.time() - t0, 2)
    out_file = out_dir / "smoke_result.json"
    out_file.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"Wrote {out_file} (cwd={os.getcwd()})")


if __name__ == "__main__":
    main()
