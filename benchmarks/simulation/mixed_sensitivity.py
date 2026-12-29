"""Check directional robustness to M42's exploratory prefill coefficient."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from zipfile import ZipFile

from benchmarks.analysis.deadlines import read
from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.simulation.mixed import MIXES, V2, metrics, policy_for, workload
from benchmarks.simulation.sweep import write
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator


def simulate(specs, policy, blocks, size, scale):
    cfg = SimulatorConfig(**json.loads(Path("configs/sim_t4_qwen3_0_6b_roofline.json").read_text()))
    cfg.prefill_ms_per_token *= scale
    cfg.total_kv_blocks = blocks
    cfg.block_size_tokens = size
    result = DiscreteEventSimulator(cfg).run(specs, policy_for(policy))
    if sorted(r.request_id for r in specs) != sorted(r.request_id for r in result.records):
        raise ValueError("Incomplete replay")
    return dict(
        policy=policy,
        scale=scale,
        elapsed=result.total_time_s,
        **metrics(result.records, result.total_time_s),
    )


def check(job):
    seed, mix, rate, blocks, policy, scale = job
    return dict(
        seed=seed,
        mix=mix,
        rate=rate,
        blocks=blocks,
        **simulate(workload(seed, mix, rate), policy, blocks, 64, scale),
    )


def replays(scale):
    for trial in ("primary", "boundary"):
        root = Path("results/gpu_" + trial)
        with ZipFile(root / "artifacts.zip") as z:
            for key, job, rows in read(root, "eval"):
                if job["policy"] != V2:
                    continue
                with z.open(key + "/trace.jsonl") as f:
                    init = next(r for r in map(json.loads, f) if r["event"] == "init")
                specs = _records_to_specs(rows)
                if len(specs) != len(rows):
                    raise ValueError("Dropped input")
                meta = dict(trial=trial, seed=job["seed"])
                elapsed = json.loads(z.read(key + "/summary.json"))["metrics"]["makespan_s"]
                yield dict(
                    **meta,
                    policy="measured_v2",
                    scale=None,
                    elapsed=elapsed,
                    **metrics(rows, elapsed),
                )
                for factor, p in product((1, scale), (V2, "adaptive_v3")):
                    yield dict(
                        **meta,
                        **simulate(specs, p, init["total_blocks"], init["block_size"], factor),
                    )


if __name__ == "__main__":
    scale = json.loads(Path("experiments/prefill_sensitivity.json").read_text())["scale"]
    write(Path("experiments/parcel_replay.csv"), list(replays(scale)))
    jobs = product(range(401, 406), MIXES, (1, 4), (64, 192), (V2, "adaptive_v3"), (scale,))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write(Path("experiments/mixed_sensitivity.csv"), list(pool.map(check, jobs)))
