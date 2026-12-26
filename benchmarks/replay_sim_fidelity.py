"""Replay real-GPU traces through the calibrated CPU simulator to measure fidelity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from headroom.metrics.collector import compute_metrics, load_records_jsonl
from headroom.schedulers import make_policy
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator
from headroom.types import RequestSpec, WorkloadClass

POLICY_MAP = {
    "vllm_default_fcfs": "fcfs",
    "fcfs_instrumented": "fcfs",
    "nested_wait": "nested_wait",
    "pascal_phase": "pascal_phase",
    "headroom_adaptive": "headroom_adaptive",
    "headroom_adaptive_v2": "headroom_adaptive_v2",
}


def _records_to_specs(records) -> list[RequestSpec]:
    specs: list[RequestSpec] = []
    for r in records:
        if r.output_tokens <= 0 or r.prompt_tokens <= 0:
            continue
        try:
            wclass = WorkloadClass(r.workload_class)
        except ValueError:
            wclass = WorkloadClass.INTERACTIVE
        reasoning = max(0, min(r.reasoning_tokens, r.output_tokens))
        cached = max(0, min(r.cached_prefix_tokens, r.prompt_tokens))
        specs.append(
            RequestSpec(
                request_id=r.request_id,
                arrival_time_s=r.arrival_time_s,
                prompt_tokens=r.prompt_tokens,
                target_output_tokens=r.output_tokens,
                reasoning_tokens=reasoning,
                prefix_group_id=r.metadata.get("prefix_group_id"),
                shared_prefix_tokens=cached,
                workload_class=wclass,
                ttft_slo_s=r.ttft_slo_s,
                ttfat_slo_s=r.ttfat_slo_s,
                tpot_slo_s=r.tpot_slo_s,
                e2e_slo_s=r.e2e_slo_s,
            )
        )
    return specs


def replay_matrix(
    matrix_dir: str | Path,
    sim_cfg_06b: str | Path,
    sim_cfg_17b: str | Path | None = None,
    out_path: str | Path = "results/tmp/fidelity.json",
) -> dict[str, Any]:
    mdir = Path(matrix_dir)
    cfg_06b_dict = json.loads(Path(sim_cfg_06b).read_text(encoding="utf-8"))
    cfg_17b_dict: dict[str, Any] | None = None
    if sim_cfg_17b is not None:
        p17 = Path(sim_cfg_17b)
        if not p17.exists():
            raise FileNotFoundError(f"1.7B simulator config not found: {p17}")
        cfg_17b_dict = json.loads(p17.read_text(encoding="utf-8"))

    comparisons: list[dict[str, Any]] = []
    for summary_file in sorted(mdir.rglob("summary.json")):
        run_dir = summary_file.parent
        rec_file = run_dir / "records.jsonl"
        if not rec_file.exists():
            continue
        meta = json.loads(summary_file.read_text(encoding="utf-8"))
        real_m = meta["metrics"]
        run_cfg = meta["config"]
        pol_real = run_cfg.get("policy_label", real_m["policy_name"])
        sim_pol = POLICY_MAP.get(pol_real)
        if not sim_pol:
            continue
        if run_cfg.get("kv_offloading_size"):
            continue
        if run_cfg.get("workload_mode") not in (
            "regime_shift",
            "diverse_memory_constrained",
            "memory_constrained",
            "bursty",
            "shared_prefix",
            "low_load",
            "heterogeneous",
        ):
            continue

        model_id = run_cfg.get("model", "")
        if model_id not in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B") or (
            "1.7B" in model_id and not cfg_17b_dict
        ):
            continue
        base_dict = dict(cfg_17b_dict if ("1.7B" in model_id and cfg_17b_dict) else cfg_06b_dict)
        if run_cfg.get("max_num_seqs"):
            base_dict["max_num_seqs"] = run_cfg["max_num_seqs"]
        if run_cfg.get("max_num_batched_tokens"):
            base_dict["max_num_batched_tokens"] = run_cfg["max_num_batched_tokens"]
        if "enable_prefix_caching" in run_cfg:
            base_dict["enable_prefix_caching"] = run_cfg["enable_prefix_caching"]
        # Use exact total_kv_blocks recorded from vLLM trace if available.
        trace_file = run_dir / "trace.jsonl"
        if trace_file.exists():
            with trace_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if '"total_blocks"' in line:
                        ev = json.loads(line)
                        if ev.get("total_blocks"):
                            base_dict["total_kv_blocks"] = int(ev["total_blocks"])
                            break

        sim_cfg = SimulatorConfig(**base_dict)
        records = load_records_jsonl(rec_file)
        specs = _records_to_specs(records)
        if not specs:
            continue

        res = DiscreteEventSimulator(sim_cfg).run(specs, make_policy(sim_pol))
        sim_m = compute_metrics(
            res.records,
            policy_name=f"sim_{sim_pol}",
            workload=real_m["workload"],
            is_simulated=True,
            makespan_s=res.total_time_s,
            peak_kv_occupancy=res.peak_kv_occupancy,
            mean_kv_occupancy=res.mean_kv_occupancy,
        )
        comparisons.append(
            {
                "run_id": str(run_dir.relative_to(mdir)),
                "model": model_id,
                "workload_mode": run_cfg.get("workload_mode"),
                "policy": pol_real,
                "sim_policy": sim_pol,
                "total_kv_blocks": sim_cfg.total_kv_blocks,
                "real": {
                    "ttft_p50_s": real_m["ttft_p50_s"],
                    "ttft_p95_s": real_m["ttft_p95_s"],
                    "e2e_p50_s": real_m["e2e_p50_s"],
                    "e2e_p95_s": real_m["e2e_p95_s"],
                    "output_tok_per_s": real_m["output_tok_per_s"],
                    "legacy_slo_attainment_rate": real_m["slo_attainment_rate"],
                    "total_preemptions": real_m["total_preemptions"],
                    "makespan_s": real_m["makespan_s"],
                },
                "simulated": {
                    "ttft_p50_s": sim_m.ttft_p50_s,
                    "ttft_p95_s": sim_m.ttft_p95_s,
                    "e2e_p50_s": sim_m.e2e_p50_s,
                    "e2e_p95_s": sim_m.e2e_p95_s,
                    "output_tok_per_s": sim_m.output_tok_per_s,
                    "slo_attainment_rate": sim_m.slo_attainment_rate,
                    "total_preemptions": sim_m.total_preemptions,
                    "makespan_s": sim_m.makespan_s,
                },
                "abs_err_e2e_p50_s": round(abs(sim_m.e2e_p50_s - real_m["e2e_p50_s"]), 4),
                "abs_err_ttft_p95_s": round(abs(sim_m.ttft_p95_s - real_m["ttft_p95_s"]), 4),
                "rel_err_tok_s": round(
                    abs(sim_m.output_tok_per_s - real_m["output_tok_per_s"])
                    / max(1.0, real_m["output_tok_per_s"]),
                    4,
                ),
            }
        )

    payload = {
        "matrix_dir": str(mdir),
        "num_comparisons": len(comparisons),
        "comparisons": comparisons,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-dir", default="results/gpu_m6")
    parser.add_argument("--sim-cfg-06b", default="configs/sim_t4_qwen3_0_6b_calibrated.json")
    parser.add_argument("--sim-cfg-17b", default="configs/sim_t4_qwen3_1_7b_calibrated.json")
    parser.add_argument("--out", default="results/tmp/fidelity.json")
    args = parser.parse_args()
    res = replay_matrix(args.matrix_dir, args.sim_cfg_06b, args.sim_cfg_17b, args.out)
    print(f"Wrote {res['num_comparisons']} sim-vs-real comparisons to {args.out}")


if __name__ == "__main__":
    main()
