"""T4 simulation error on the held-out, measured output lengths."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from statistics import mean

from benchmarks.replay_sim_fidelity import _records_to_specs
from headroom.metrics.collector import compute_metrics
from headroom.schedulers import make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.types import RequestRecord


def replay(root):
    ledger = json.loads((root / "usage.json").read_text())
    path = root / "artifacts.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != ledger["sha256"]:
        raise ValueError("Checksum mismatch")
    cfg = SimulatorConfig(**json.loads(Path("configs/sim_t4_qwen3_0_6b_roofline.json").read_text()))
    output = []
    with zipfile.ZipFile(path) as z:
        for seed in sorted({v["seed"] for k, v in ledger["jobs"].items() if k.startswith("eval")}):
            keys = [
                k for k, v in ledger["jobs"].items() if k.startswith("eval") and v["seed"] == seed
            ]
            trace = next(k for k in keys if k + "/trace.jsonl" in z.namelist())
            with z.open(trace + "/trace.jsonl") as f:
                init = next(ev for ev in map(json.loads, f) if ev["event"] == "init")
            cfg.total_kv_blocks = init["total_blocks"]
            cfg.block_size_tokens = init["block_size"]
            if cfg.total_kv_blocks <= 0:
                raise ValueError("Unknown geometry")
            for k in keys:
                m = json.loads(z.read(k + "/manifest.json"))
                c = m["config"]
                if "T4" not in m["gpu"] or c["model"] != cfg.model_name:
                    raise ValueError("Calibration applies to 0.6B T4 only")
                real = json.loads(z.read(k + "/summary.json"))["metrics"]
                rows = [
                    RequestRecord(**x)
                    for x in map(json.loads, z.read(k + "/records.jsonl").splitlines())
                ]
                specs = _records_to_specs(rows)
                result = DiscreteEventSimulator(cfg).run(specs, make_policy(c["policy_label"]))
                if len(result.records) != len(rows):
                    raise ValueError("Incomplete replay")
                sim = compute_metrics(
                    result.records, c["policy_label"], "graded_holdout", True, result.total_time_s
                )
                output.append(
                    dict(
                        seed=seed,
                        policy=c["policy_label"],
                        blocks=cfg.total_kv_blocks,
                        block_size=cfg.block_size_tokens,
                        real_s=real["makespan_s"],
                        sim_s=sim.makespan_s,
                        real_p95=real["ttft_p95_s"],
                        sim_p95=sim.ttft_p95_s,
                        observed_hits=sum(r.cached_prefix_tokens for r in rows),
                        failures=sim.num_failed,
                    )
                )
    return dict(
        runs=output,
        makespan_mape_pct=100 * mean(abs(x["sim_s"] / x["real_s"] - 1) for x in output),
        ttft_p95_mae_s=mean(abs(x["real_p95"] - x["sim_p95"]) for x in output),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(replay(parser.parse_args().root), indent=2))
