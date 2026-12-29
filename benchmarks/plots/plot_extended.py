"""Generate M12 extended observability & research charts strictly from raw artifacts.

Charts written to ``results/charts/extended/``:
1. ``roofline_fidelity_before_after.png`` — M6 linear vs M9 roofline sim-vs-real error + T4 batch curve
2. ``headroom_v2_vs_nested_wait_gpu.png`` — REAL GPU comparison of fcfs, nested_wait, v1, v2 on W1 & W5
3. ``diverse_zero_cache_and_offload.png`` — REAL GPU M10-A diverse zero-cache + M10-B PCIe vs prefill crossover
4. ``regime_shift_timeline.png`` — REAL GPU M10-C KV occupancy, queue depth, and per-phase SLO
5. ``qwen3_4b_natural_pressure.png`` — REAL GPU M10-D Qwen3-4B natural KV pool (no artificial cap)
6. ``length_prediction_noise_curve.png`` — SIMULATED roofline goodput vs log-normal predictor noise sigma
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("results/charts/extended")

COLORS = {
    "fcfs_instrumented": "#64748b",
    "fcfs": "#64748b",
    "nested_wait": "#2563eb",
    "pascal_phase": "#d97706",
    "headroom_adaptive": "#9333ea",
    "headroom_adaptive_v2": "#059669",
    "srpt_oracle": "#dc2626",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_roofline_fidelity() -> None:
    old = _load_json(Path("results/gpu_m6/sim_vs_real_fidelity.json"))["comparisons"]
    new = _load_json(Path("results/gpu_m9/sim_vs_real_fidelity_roofline.json"))["comparisons"]
    sw06 = _load_json(Path("results/gpu_m9/roofline_bench_06b.json"))["sweep_points"]
    sw17 = _load_json(Path("results/gpu_m9/roofline_bench_17b.json"))["sweep_points"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Real vs simulated throughput scatter across 27 M6 runs
    ax = axes[0]
    real_x = [c["real"]["output_tok_per_s"] for c in old]
    lin_y = [c["simulated"]["output_tok_per_s"] for c in old]
    roof_y = [c["simulated"]["output_tok_per_s"] for c in new]
    ax.scatter(real_x, lin_y, color="#dc2626", alpha=0.7, s=36, label=f"Linear (err {np.mean([c['rel_err_tok_s'] for c in old])*100:.1f}%)")
    ax.scatter(real_x, roof_y, color="#059669", alpha=0.85, s=36, label=f"Roofline (err {np.mean([c['rel_err_tok_s'] for c in new])*100:.1f}%)")
    mx = max(max(real_x), max(lin_y), max(roof_y)) * 1.1
    ax.plot([0, mx], [0, mx], linestyle="--", color="#334155", linewidth=1.0, label="y = x (exact)")
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    ax.set_xlabel("Real GPU Output Throughput (tok/s)")
    ax.set_ylabel("Simulated Output Throughput (tok/s)")
    ax.set_title("Sim-vs-Real Throughput (27 M6 Runs, Tesla T4)")
    ax.legend(frameon=False, fontsize=8.5)
    _style_ax(ax)

    # Right: Real GPU batch-size scaling curves (L=128 vs L=1024)
    ax = axes[1]
    for label, pts, ls, col in (
        ("0.6B, L=128", [p for p in sw06 if p.get("kv_len") == 128 and "agg_tok_s" in p], "-", "#2563eb"),
        ("0.6B, L=1024", [p for p in sw06 if p.get("kv_len") == 1024 and "agg_tok_s" in p], "--", "#60a5fa"),
        ("1.7B, L=128", [p for p in sw17 if p.get("kv_len") == 128 and "agg_tok_s" in p], "-", "#059669"),
        ("1.7B, L=1024", [p for p in sw17 if p.get("kv_len") == 1024 and "agg_tok_s" in p], "--", "#34d399"),
    ):
        pts = sorted(pts, key=lambda p: p["batch_size"])
        ax.plot([p["batch_size"] for p in pts], [p["agg_tok_s"] for p in pts], marker="o", linestyle=ls, color=col, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Concurrent Decode Batch Size B")
    ax.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax.set_title("Real GPU Batch Amortization & KV Saturation (T4)")
    ax.legend(frameon=False, fontsize=8.5)
    _style_ax(ax)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "roofline_fidelity_before_after.png", dpi=160)
    plt.close(fig)


def plot_v2_vs_nested_wait() -> None:
    def _m(path: str) -> dict[str, Any]:
        return _load_json(Path(path))["metrics"]

    groups = [
        ("W1 0.6B (s42)", {
            "fcfs_instrumented": _m("results/gpu_m6/w1_mc_06b__fcfs_instrumented__s42/summary.json"),
            "nested_wait": _m("results/gpu_m6/w1_mc_06b__nested_wait__s42/summary.json"),
            "headroom_adaptive": _m("results/gpu_m6/w1_mc_06b__headroom_adaptive__s42/summary.json"),
            "headroom_adaptive_v2": _m("results/gpu_m9/w1_mc_06b__headroom_adaptive_v2__s42/summary.json"),
        }),
        ("W1 0.6B (s43)", {
            "fcfs_instrumented": _m("results/gpu_m6/w1_mc_06b__fcfs_instrumented__s43/summary.json"),
            "nested_wait": _m("results/gpu_m6/w1_mc_06b__nested_wait__s43/summary.json"),
            "headroom_adaptive": _m("results/gpu_m6/w1_mc_06b__headroom_adaptive__s43/summary.json"),
            "headroom_adaptive_v2": _m("results/gpu_m9/w1_mc_06b__headroom_adaptive_v2__s43/summary.json"),
        }),
        ("W5 1.7B (s42)", {
            "fcfs_instrumented": _m("results/gpu_m6/w5_mc_17b__fcfs_instrumented__s42/summary.json"),
            "nested_wait": _m("results/gpu_m6/w5_mc_17b__nested_wait__s42/summary.json"),
            "headroom_adaptive": _m("results/gpu_m6/w5_mc_17b__headroom_adaptive__s42/summary.json"),
            "headroom_adaptive_v2": _m("results/gpu_m9/w5_mc_17b__headroom_adaptive_v2__s42/summary.json"),
        }),
    ]
    pols = ["fcfs_instrumented", "nested_wait", "headroom_adaptive", "headroom_adaptive_v2"]
    labels = ["FCFS", "NestedWAIT", "Headroom v1", "Headroom v2"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    x = np.arange(len(groups))
    w = 0.19
    specs = [
        ("slo_attainment_rate", "SLO Attainment (%)", 100.0),
        ("slo_goodput_tok_per_s", "SLO Goodput (tok/s)", 1.0),
        ("total_preemptions", "Total Preemptions", 1.0),
    ]
    for ax, (metric, ylabel, scale) in zip(axes, specs, strict=True):
        for i, (pol, lbl) in enumerate(zip(pols, labels, strict=True)):
            vals = [g[1][pol][metric] * scale for g in groups]
            ax.bar(x + (i - 1.5) * w, vals, width=w, color=COLORS[pol], label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} (REAL GPU, T4)")
        _style_ax(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "headroom_v2_vs_nested_wait_gpu.png", dpi=160)
    plt.close(fig)


def plot_diverse_and_offload() -> None:
    m10a_path = Path("results/gpu_m10/m10a_summary.json")
    pcie06_path = Path("results/gpu_m10/pcie_06b_17b.json")
    pf06_path = Path("results/gpu_m10/prefill_06b.json")
    pf17_path = Path("results/gpu_m10/prefill_17b.json")
    if not (m10a_path.exists() and pcie06_path.exists() and pf06_path.exists()):
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Left: M10-A zero-cache diverse prompts
    ax = axes[0]
    m10a = [r for r in _load_json(m10a_path)["runs"] if r["status"] == "ok" and not r["prefix_caching"]]
    pol_labels = [r["policy"].replace("_instrumented", "").replace("headroom_adaptive_v2", "adaptive_v2") for r in m10a]
    vals = [r["slo_goodput_tok_per_s"] for r in m10a]
    cols = [COLORS.get(r["policy"], "#475569") for r in m10a]
    bars = ax.bar(pol_labels, vals, color=cols)
    for b, r in zip(bars, m10a, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{r['slo_attainment_rate']*100:.0f}%\n({r['total_preemptions']}p)", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("SLO Goodput (tok/s)")
    ax.set_title("M10-A Diverse Zero-Cache-Hit (0.6B, REAL GPU)")
    _style_ax(ax)

    # Right: M10-B PCIe D2H+H2D vs vLLM prefill recompute
    ax = axes[1]
    pcie06 = _load_json(pcie06_path)["rows"]
    pf06 = _load_json(pf06_path)["rows"]
    ax.plot([r["kv_len"] for r in pcie06], [r["round_trip_ms"] for r in pcie06], marker="o", color="#dc2626", label="PCIe D2H+H2D RT (112 KiB/tok)")
    ax.plot([r["kv_len"] for r in pcie06], [r["h2d_ms"] for r in pcie06], marker="^", linestyle=":", color="#f97316", label="PCIe H2D restore only")
    ax.plot([r["kv_len"] for r in pf06], [r["median_prefill_ms"] for r in pf06], marker="s", color="#2563eb", label="Qwen3-0.6B prefill recompute")
    if pf17_path.exists():
        pf17 = _load_json(pf17_path)["rows"]
        ax.plot([r["kv_len"] for r in pf17], [r["median_prefill_ms"] for r in pf17], marker="s", color="#059669", label="Qwen3-1.7B prefill recompute")
    ax.set_xscale("log", base=2)
    ax.set_xticks([128, 256, 512, 1024, 2048, 4096])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Context Length L (tokens)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("M10-B KV Offload vs Recompute Crossover (T4 PCIe)")
    ax.legend(frameon=False, fontsize=8)
    _style_ax(ax)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "diverse_zero_cache_and_offload.png", dpi=160)
    plt.close(fig)


def plot_regime_shift_timeline() -> None:
    m10c_dir = Path("results/gpu_m10")
    pols = ("fcfs_instrumented", "nested_wait", "headroom_adaptive_v2")
    runs = [(p, m10c_dir / f"m10c_regime_06b__{p}__s42") for p in pols]
    runs = [(p, d) for p, d in runs if (d / "trace.jsonl").exists() and (d / "records.jsonl").exists()]
    if not runs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    ax_kv = axes[0]
    for p, d in runs:
        steps = [
            ev
            for ln in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip() and (ev := json.loads(ln)).get("event") == "step"
        ]
        if not steps:
            continue
        t0 = steps[0]["time_s"]
        ax_kv.plot([s["time_s"] - t0 for s in steps], [s["kv_usage"] * 100.0 for s in steps], label=p.replace("_instrumented", ""), color=COLORS[p], linewidth=1.3, alpha=0.9)
    ax_kv.set_xlabel("Trace Time (s)")
    ax_kv.set_ylabel("KV Cache Occupancy (%)")
    ax_kv.set_title("M10-C Regime-Shift KV Occupancy (REAL GPU, 0.6B)")
    ax_kv.legend(frameon=False, fontsize=8)
    _style_ax(ax_kv)

    # Right: Per-phase SLO attainment
    ax_ph = axes[1]
    x = np.arange(3)
    w = 0.25
    for idx, (p, d) in enumerate(runs):
        recs = [json.loads(ln) for ln in (d / "records.jsonl").read_text().splitlines() if ln.strip()]
        ph_vals = []
        for ph in (1, 2, 3):
            sub = [r for r in recs if (r.get("metadata") or {}).get("regime_phase") == ph]
            if not sub:
                ph_vals.append(0.0)
            else:
                ok = sum(
                    1
                    for r in sub
                    if r["status"] == "completed"
                    and r["completion_time_s"] is not None
                    and (r["completion_time_s"] - r["arrival_time_s"]) <= r["e2e_slo_s"]
                )
                ph_vals.append(100.0 * ok / len(sub))
        ax_ph.bar(x + (idx - 1) * w, ph_vals, width=w, color=COLORS[p], label=p.replace("_instrumented", ""))
    ax_ph.set_xticks(x)
    ax_ph.set_xticklabels(["Phase 1\n(Interactive Burst)", "Phase 2\n(Reasoning+Long)", "Phase 3\n(Mixed Recovery)"], fontsize=8.5)
    ax_ph.set_ylabel("E2E SLO Attainment (%)")
    ax_ph.set_ylim(0, 110)
    ax_ph.set_title("Per-Phase SLO Across Non-Stationary Regimes")
    ax_ph.legend(frameon=False, fontsize=8)
    _style_ax(ax_ph)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "regime_shift_timeline.png", dpi=160)
    plt.close(fig)


def plot_qwen3_4b_natural() -> None:
    p = Path("results/gpu_m10/m10d_summary.json")
    if not p.exists():
        return
    runs = [r for r in _load_json(p)["runs"] if r["status"] == "ok"]
    if not runs:
        return

    int_ttft: list[float] = []
    rea_ttft: list[float] = []
    for r in runs:
        rec_file = Path("results/gpu_m10") / r["run_id"] / "records.jsonl"
        recs = [json.loads(ln) for ln in rec_file.read_text().splitlines() if ln.strip()]
        iv = sorted(x["first_token_time_s"] - x["arrival_time_s"] for x in recs if x["workload_class"] == "interactive" and x["first_token_time_s"] is not None)
        rv = sorted(x["first_token_time_s"] - x["arrival_time_s"] for x in recs if x["workload_class"] == "reasoning" and x["first_token_time_s"] is not None)
        int_ttft.append(float(np.median(iv)) if iv else 0.0)
        rea_ttft.append(float(np.median(rv)) if rv else 0.0)

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2))
    names = [r["policy"].replace("_instrumented", "").replace("headroom_adaptive_v2", "adaptive_v2") for r in runs]
    cols = [COLORS.get(r["policy"], "#475569") for r in runs]

    for ax, vals, title, fmt in (
        (axes[0], int_ttft, "Interactive TTFT Median (s)", "{:.2f}s"),
        (axes[1], rea_ttft, "Reasoning TTFT Median (s)", "{:.2f}s"),
        (axes[2], [r["output_tok_per_s"] for r in runs], "Output Throughput (tok/s)", "{:.1f}"),
    ):
        bars = ax.bar(names, vals, color=cols)
        max_v = max(vals) if vals else 0.0
        for i, (b, v) in enumerate(zip(bars, vals, strict=True)):
            lbl = fmt.format(v)
            if ax is axes[2]:
                lbl += f"\n({runs[i]['total_preemptions']}p)"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max_v * 0.02, lbl, ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(1e-3, max_v * 1.22))
        ax.set_ylabel(title)
        ax.set_title(title)
        _style_ax(ax)

    fig.suptitle("M10-D Qwen/Qwen3-4B Natural T4 KV Pool (512 blocks, no cap, 0/20 diff, REAL GPU)", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "qwen3_4b_natural_pressure.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_length_prediction_noise() -> None:
    p = Path("results/sim/length_prediction_study.json")
    if not p.exists():
        return
    data = _load_json(p)
    wl = data["workloads"].get("memory_constrained")
    if not wl:
        return

    noisy = sorted([e for e in wl if e["synthetic_noise_sweep"]], key=lambda e: e["noise_sigma"])
    by_lbl = {e["label"]: e for e in wl}

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    xs = [e["noise_sigma"] for e in noisy]
    ys = [e["goodput_tok_s"]["mean"] for e in noisy]
    es = [e["goodput_tok_s"]["std"] for e in noisy]
    ax.errorbar(xs, ys, yerr=es, marker="o", color="#2563eb", capsize=3, label="headroom_adaptive_v2 + synthetic predictor (noise σ)")

    for lbl, col, ls, disp in (
        ("srpt_oracle", "#dc2626", "--", "srpt_oracle (oracle=True)"),
        ("headroom_adaptive_v2_ridge", "#059669", "-.", "adaptive_v2 + ridge predictor (real CV)"),
        ("headroom_adaptive_v2_ewma", "#9333ea", ":", "adaptive_v2 + class EWMA"),
        ("nested_wait", "#0284c7", ":", "nested_wait"),
        ("fcfs", "#64748b", "--", "fcfs"),
    ):
        if lbl in by_lbl:
            ax.axhline(by_lbl[lbl]["goodput_tok_s"]["mean"], color=col, linestyle=ls, linewidth=1.4, label=disp)

    ax.set_xlabel("Log-Normal Output-Length Prediction Noise σ")
    ax.set_ylabel("SLO-Compliant Goodput (tok/s)")
    ax.set_title("Value of Output-Length Prediction (SIMULATED, Roofline 0.6B, 5 seeds)")
    ax.legend(frameon=False, fontsize=8, loc="best")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "length_prediction_noise_curve.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (
        plot_roofline_fidelity,
        plot_v2_vs_nested_wait,
        plot_diverse_and_offload,
        plot_regime_shift_timeline,
        plot_qwen3_4b_natural,
        plot_length_prediction_noise,
    ):
        fn()
    generated = sorted(p.name for p in OUT_DIR.glob("*.png"))
    print(f"Generated {len(generated)} charts in {OUT_DIR}: {generated}")


if __name__ == "__main__":
    main()
