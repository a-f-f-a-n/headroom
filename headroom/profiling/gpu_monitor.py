"""Lightweight background GPU utilization and memory sampler using nvidia-smi."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass


@dataclass
class GpuSample:
    timestamp_s: float
    utilization_pct: float
    memory_used_mb: float
    memory_total_mb: float
    power_w: float | None = None
    monotonic_s: float | None = None


class GpuMonitor:
    """Polls nvidia-smi in a background thread. Safely no-ops on CPU-only hosts."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.samples: list[GpuSample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._available = shutil.which("nvidia-smi") is not None

    def _poll_once(self) -> GpuSample | None:
        if not self._available:
            return None
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3.0,
            ).strip()
            if not out:
                return None
            first_line = out.splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            util = float(parts[0])
            mem_used = float(parts[1])
            mem_total = float(parts[2])
            try:
                power = float(parts[3]) if len(parts) > 3 else None
            except ValueError:
                # Power telemetry is optional on some virtual GPUs.
                power = None
            return GpuSample(
                timestamp_s=time.time(),
                monotonic_s=time.monotonic(),
                utilization_pct=util,
                memory_used_mb=mem_used,
                memory_total_mb=mem_total,
                power_w=power,
            )
        except Exception:
            return None

    def _run(self) -> None:
        while not self._stop.is_set():
            sample = self._poll_once()
            if sample is not None:
                self.samples.append(sample)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if not self._available or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[GpuSample]:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.samples

    def summary(self) -> dict[str, float | int | None]:
        if not self.samples:
            return {
                "num_samples": 0,
                "gpu_util_mean_pct": None,
                "gpu_util_max_pct": None,
                "gpu_mem_peak_mb": None,
                "gpu_mem_total_mb": None,
            }
        utils = [s.utilization_pct for s in self.samples]
        mems = [s.memory_used_mb for s in self.samples]
        return {
            "num_samples": len(self.samples),
            "gpu_util_mean_pct": round(sum(utils) / len(utils), 2),
            "gpu_util_max_pct": round(max(utils), 2),
            "gpu_mem_peak_mb": round(max(mems), 2),
            "gpu_mem_total_mb": round(self.samples[0].memory_total_mb, 2),
        }

    def to_dicts(self) -> list[dict]:
        return [asdict(s) for s in self.samples]
