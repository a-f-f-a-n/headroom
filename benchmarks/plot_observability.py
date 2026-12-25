"""Programmatic observability charts generated strictly from raw JSON/JSONL artifacts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from headroom.metrics.collector import load_records_jsonl


def _load_matrix_runs(matrix_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not matrix_dir.exists():
        return runs
    for sf in sorted(matrix_dir.rglob("summary.json")):
        if sf.name == "matrix_summary.json":
            continue
        meta = json.loads(sf.read_text(encoding="utf-8"))
        meta["_dir"] = sf.parent
        meta["_rel"] = str(sf.parent.relative_to(matrix_dir))
        runs.append(meta)
    return runs


def _load_trace(trace_path: Path) -> list[dict[str, Any]]:
    if not trace_path.exists():
        return []
    out: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def plot_kv_and_preemptions_timeline(
    runs: list[dict[str, Any]],
    out_path: Path,
    workload_tag: str = "memory_constrained",
    model_substr: str = "0.6B",
    target_seed: int = 42,
) -> Path | None:
    chosen = []
    want_policies = ("fcfs_instrumented", "nested_wait", "pascal_phase", "headroom_adaptive")
    for pol in want_policies:
        for r in runs:
            cfg = r.get("config", {})
            if (
                cfg.get("workload_mode") == workload_tag
                and model_substr in cfg.get("model", "")
                and cfg.get("seed") == target_seed
                and cfg.get("policy_label") == pol
                and (r["_dir"] / "trace.jsonl").exists()
            ):
                chosen.append((pol, r))
                break
    if not chosen:
        return None

    fig, axes = plt.subplots(len(chosen), 1, figsize=(10.5, 2.7 * len(chosen)), sharex=True)
    if len(chosen) == 1:
        axes = [axes]

    for ax, (pol, meta) in zip(axes, chosen, strict=True):
        events = _load_trace(meta["_dir"] / "trace.jsonl")
        steps = [e for e in events if e.get("event") == "step"]
        preempts = [e for e in events if e.get("event") == "preempt"]
        if steps:
            ts = [float(e.get("time_s", 0.0)) for e in steps]
            kvs = [float(e.get("kv_usage", 0.0)) * 100.0 for e in steps]
            qs = [int(e.get("num_waiting", 0)) for e in steps]
            ax.plot(ts, kvs, color="#1f77b4", linewidth=1.6, label="KV Occupancy (%)")
            ax2 = ax.twinx()
            ax2.fill_between(ts, qs, color="#ff7f0e", alpha=0.22, label="Waiting Queue")
            ax2.set_ylabel("Waiting Reqs", color="#ff7f0e", fontsize=8)
            ax2.tick_params(axis="y", labelcolor="#ff7f0e", labelsize=8)
        if preempts:
            pts = [float(e.get("time_s", 0.0)) for e in preempts]
            pkvs = [float(e.get("kv_usage", 1.0)) * 100.0 for e in preempts]
            ax.scatter(pts, pkvs, color="#d62728", marker="x", s=28, zorder=5, label=f"Preemptions ({len(preempts)})")
        ax.set_ylim(0, 110)
        ax.set_ylabel("KV %", fontsize=9)
        ax.set_title(f"{pol} — {workload_tag} ({model_substr}, seed={target_seed}) (REAL GPU)", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8)

    axes[-1].set_xlabel("Elapsed Time (s)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_gpu_policy_comparison(runs: list[dict[str, Any]], out_path: Path) -> Path | None:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        cfg = r.get("config", {})
        wmode = cfg.get("workload_mode", "unknown")
        if wmode == "calibration":
            continue
        model_short = Path(cfg.get("model", "")).name.replace("Qwen3-", "")
        wkey = f"{wmode}\n({model_short})"
        pol = cfg.get("policy_label", r["metrics"]["policy_name"])
        grouped[wkey][pol].append(r["metrics"])

    if not grouped:
        return None
    wkeys = sorted(grouped.keys())
    policies = sorted({p for wk in wkeys for p in grouped[wk]})
    metrics_spec = [
        ("slo_attainment_rate", "SLO Attainment (%)", 100.0),
        ("ttft_p95_s", "TTFT P95 (s)", 1.0),
        ("slo_goodput_tok_per_s", "SLO Goodput (tok/s)", 1.0),
        ("total_preemptions", "Total Preemptions", 1.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    x = np.arange(len(wkeys))
    width = 0.8 / max(1, len(policies))

    for ax, (mkey, ylabel, scale) in zip(axes.flat, metrics_spec, strict=True):
        for i, pol in enumerate(policies):
            means, stds = [], []
            for wk in wkeys:
                vals = [row[mkey] * scale for row in grouped[wk].get(pol, []) if row.get(mkey) is not None]
                means.append(float(np.mean(vals)) if vals else 0.0)
                stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
            ax.bar(
                x + (i - (len(policies) - 1) / 2) * width,
                means,
                width,
                yerr=stds if any(s > 0 for s in stds) else None,
                capsize=2,
                label=pol,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(wkeys, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(5, len(policies)), fontsize=8, frameon=True)
    fig.suptitle("Real-GPU Policy Comparison Across Workloads (mean ± std over seeds) (REAL GPU)", y=0.99, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_class_latency_breakdown(runs: list[dict[str, Any]], out_path: Path) -> Path | None:
    target_runs = [
        r for r in runs
        if r.get("config", {}).get("workload_mode") in ("memory_constrained", "bursty")
        and "0.6B" in r.get("config", {}).get("model", "")
        and r.get("config", {}).get("seed") == 42
        and (r["_dir"] / "records.jsonl").exists()
    ]
    if not target_runs:
        return None

    modes = sorted({r["config"]["workload_mode"] for r in target_runs})
    fig, axes = plt.subplots(1, len(modes), figsize=(6.2 * len(modes), 4.6), sharey=False)
    if len(modes) == 1:
        axes = [axes]

    for ax, mode in zip(axes, modes, strict=True):
        mruns = [r for r in target_runs if r["config"]["workload_mode"] == mode]
        classes = sorted({
            rec.workload_class
            for mr in mruns
            for rec in load_records_jsonl(mr["_dir"] / "records.jsonl")
            if rec.status == "completed"
        })
        policies = sorted({mr["config"]["policy_label"] for mr in mruns})
        x = np.arange(len(classes))
        width = 0.8 / max(1, len(policies))
        for i, pol in enumerate(policies):
            mr = next(r for r in mruns if r["config"]["policy_label"] == pol)
            recs = load_records_jsonl(mr["_dir"] / "records.jsonl")
            vals = []
            for cls in classes:
                e2es = [rc.e2e_latency_s for rc in recs if rc.workload_class == cls and rc.status == "completed" and rc.e2e_latency_s is not None]
                vals.append(float(np.percentile(e2es, 95)) if e2es else 0.0)
            ax.bar(x + (i - (len(policies) - 1) / 2) * width, vals, width, label=pol)
        ax.set_xticks(x)
        ax.set_xticklabels(classes, fontsize=9)
        ax.set_ylabel("E2E Latency P95 (s)")
        ax.set_title(f"{mode} — Qwen3-0.6B (REAL GPU)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=7)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_low_load_check(runs: list[dict[str, Any]], out_path: Path) -> Path | None:
    low = [r for r in runs if r.get("config", {}).get("workload_mode") == "low_load"]
    if not low:
        return None
    low.sort(key=lambda r: r["config"]["policy_label"])
    pols = [r["config"]["policy_label"] for r in low]
    ttft_p50 = [r["metrics"]["ttft_p50_s"] * 1000.0 for r in low]
    ttft_p95 = [r["metrics"]["ttft_p95_s"] * 1000.0 for r in low]
    e2e_p50 = [r["metrics"]["e2e_p50_s"] for r in low]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    x = np.arange(len(pols))
    w = 0.36
    ax1.bar(x - w / 2, ttft_p50, w, label="TTFT P50")
    ax1.bar(x + w / 2, ttft_p95, w, label="TTFT P95")
    ax1.set_xticks(x)
    ax1.set_xticklabels(pols, rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("TTFT (ms)")
    ax1.set_title("Low-Load TTFT Overhead Check (REAL GPU)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.bar(x, e2e_p50, 0.5, color="#2ca02c")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pols, rotation=15, ha="right", fontsize=8)
    ax2.set_ylabel("E2E P50 (s)")
    ax2.set_title("Low-Load E2E Median (REAL GPU)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_goodput_vs_fairness(runs: list[dict[str, Any]], out_path: Path) -> Path | None:
    sub = [
        r for r in runs
        if r.get("config", {}).get("workload_mode") in ("memory_constrained", "bursty")
    ]
    if not sub:
        return None
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    markers = {"memory_constrained": "o", "bursty": "s"}
    for r in sub:
        m = r["metrics"]
        wmode = r["config"]["workload_mode"]
        model_s = Path(r["config"]["model"]).name.replace("Qwen3-", "")
        label = f"{r['config']['policy_label']} ({wmode[:3]}/{model_s})"
        ax.scatter(m["slo_goodput_tok_per_s"], m["class_jain_fairness"], s=65, marker=markers.get(wmode, "o"))
        ax.annotate(label, (m["slo_goodput_tok_per_s"], m["class_jain_fairness"]), xytext=(4, 4), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("SLO-Compliant Goodput (output tok/s)")
    ax.set_ylabel("Jain Fairness Index [0–1]")
    ax.set_title("Goodput vs. Cross-Class Fairness (REAL GPU)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_sim_vs_real_fidelity(fidelity_json: Path, out_path: Path) -> Path | None:
    if not fidelity_json.exists():
        return None
    data = json.loads(fidelity_json.read_text(encoding="utf-8"))
    comps = data.get("comparisons", [])
    if not comps:
        return None
    labels = [c["run_id"][:26] for c in comps]
    real_e2e = [c["real"]["e2e_p50_s"] for c in comps]
    sim_e2e = [c["simulated"]["e2e_p50_s"] for c in comps]
    real_tps = [c["real"]["output_tok_per_s"] for c in comps]
    sim_tps = [c["simulated"]["output_tok_per_s"] for c in comps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    mx1 = max(real_e2e + sim_e2e + [1.0]) * 1.1
    ax1.scatter(real_e2e, sim_e2e, s=55)
    ax1.plot([0, mx1], [0, mx1], "k--", linewidth=1, alpha=0.6)
    ax1.set_xlabel("Real GPU E2E P50 (s)")
    ax1.set_ylabel("Simulated E2E P50 (s)")
    ax1.set_title("E2E P50 Fidelity (SIMULATED vs REAL GPU)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    mx2 = max(real_tps + sim_tps + [1.0]) * 1.1
    ax2.scatter(real_tps, sim_tps, s=55, color="#ff7f0e")
    ax2.plot([0, mx2], [0, mx2], "k--", linewidth=1, alpha=0.6)
    ax2.set_xlabel("Real GPU Throughput (tok/s)")
    ax2.set_ylabel("Simulated Throughput (tok/s)")
    ax2.set_title(f"Throughput Fidelity across {len(labels)} runs (SIMULATED vs REAL GPU)")
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_calibrated_ablations(ablation_json: Path, out_path: Path) -> Path | None:
    if not ablation_json.exists():
        return None
    data = json.loads(ablation_json.read_text(encoding="utf-8"))
    rows = data.get("results", [])
    if not rows:
        return None
    workloads = data.get("workloads") or sorted({r["workload"].rsplit("_s", 1)[0] for r in rows})
    variants = data.get("variants") or sorted({r["policy_name"] for r in rows})

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["workload"].rsplit("_s", 1)[0]][r["policy_name"]].append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(variants))
    width = 0.8 / max(1, len(workloads))
    for i, wl in enumerate(workloads):
        slos = [float(np.mean([r["slo_attainment_rate"] * 100.0 for r in grouped[wl].get(v, [])])) for v in variants]
        pre = [float(np.mean([r["total_preemptions"] for r in grouped[wl].get(v, [])])) for v in variants]
        ax1.bar(x + (i - (len(workloads) - 1) / 2) * width, slos, width, label=wl)
        ax2.bar(x + (i - (len(workloads) - 1) / 2) * width, pre, width, label=wl)

    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, rotation=22, ha="right", fontsize=8)
    ax1.set_ylabel("SLO Attainment (%)")
    ax1.set_title("Ablation: SLO Attainment (SIMULATED, CALIBRATED)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(variants, rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("Mean Preemptions")
    ax2.set_title("Ablation: Preemptions (SIMULATED, CALIBRATED)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_all_observability_charts(
    matrix_dir: str | Path = "results/gpu_m6",
    fidelity_json: str | Path = "results/gpu_m6/sim_vs_real_fidelity.json",
    ablation_json: str | Path = "results/sim/calibrated_ablations.json",
    out_dir: str | Path = "results/charts/observability",
) -> list[Path]:
    mdir = Path(matrix_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    runs = _load_matrix_runs(mdir)
    saved: list[Path] = []
    for res in (
        plot_kv_and_preemptions_timeline(runs, odir / "gpu_kv_and_preemptions_timeline.png"),
        plot_gpu_policy_comparison(runs, odir / "gpu_policy_comparison.png"),
        plot_class_latency_breakdown(runs, odir / "gpu_class_latency_breakdown.png"),
        plot_low_load_check(runs, odir / "gpu_low_load_check.png"),
        plot_goodput_vs_fairness(runs, odir / "gpu_goodput_vs_fairness.png"),
        plot_sim_vs_real_fidelity(Path(fidelity_json), odir / "sim_vs_real_fidelity.png"),
        plot_calibrated_ablations(Path(ablation_json), odir / "calibrated_ablations.png"),
    ):
        if res is not None:
            saved.append(res)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-dir", default="results/gpu_m6")
    parser.add_argument("--fidelity", default="results/gpu_m6/sim_vs_real_fidelity.json")
    parser.add_argument("--ablations", default="results/sim/calibrated_ablations.json")
    parser.add_argument("--out-dir", default="results/charts/observability")
    args = parser.parse_args()
    paths = generate_all_observability_charts(args.matrix_dir, args.fidelity, args.ablations, args.out_dir)
    for p in paths:
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
