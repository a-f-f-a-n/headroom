"""Generate publication-style Matplotlib charts directly from raw JSON results."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _group_by_workload_policy(results: list[dict]) -> dict[str, dict[str, list[dict]]]:
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in results:
        base_wl = row["workload"].rsplit("_s", 1)[0]
        grouped[base_wl][row["policy_name"]].append(row)
    return grouped


def generate_charts(summary_json: str | Path, out_dir: str | Path = "results/charts") -> list[Path]:
    data = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    results = data["results"]
    is_sim = data.get("is_simulated", True)
    tag = " (SIMULATED)" if is_sim else " (REAL GPU)"

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grouped = _group_by_workload_policy(results)
    workloads = sorted(grouped.keys())
    policies = data.get("policies") or sorted({r["policy_name"] for r in results})

    saved: list[Path] = []

    def _bar_chart(metric_key: str, ylabel: str, title: str, filename: str, scale: float = 1.0) -> None:
        fig, ax = plt.subplots(figsize=(12, 5.2))
        x = np.arange(len(workloads))
        width = 0.82 / max(1, len(policies))
        for i, pol in enumerate(policies):
            means = []
            for wl in workloads:
                rows = grouped[wl].get(pol, [])
                vals = [r[metric_key] * scale for r in rows if r.get(metric_key) is not None]
                means.append(float(np.mean(vals)) if vals else 0.0)
            label = f"{pol} *" if pol.endswith("oracle") else pol
            ax.bar(x + (i - (len(policies) - 1) / 2) * width, means, width, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(workloads, rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title + tag)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        p = out / filename
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    _bar_chart("slo_attainment_rate", "SLO Attainment (%)", "SLO Attainment Rate by Policy & Workload", "slo_attainment.png", scale=100.0)
    _bar_chart("ttft_p95_s", "TTFT P95 (s)", "P95 Time to First Token", "ttft_p95.png")
    _bar_chart("slo_goodput_tok_per_s", "Goodput (output tok/s)", "SLO-Compliant Goodput", "slo_goodput.png")
    _bar_chart("class_jain_fairness", "Jain Fairness Index [0–1]", "Cross-Class SLO Fairness", "fairness.png")
    _bar_chart("recompute_overhead_ratio", "Recompute Overhead (%)", "Preemption Recomputation Overhead", "recompute_overhead.png", scale=100.0)

    # Trade-off scatter on heterogeneous workload (goodput vs fairness)
    if "heterogeneous" in grouped:
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        for pol in policies:
            rows = grouped["heterogeneous"].get(pol, [])
            if not rows:
                continue
            gx = float(np.mean([r["slo_goodput_tok_per_s"] for r in rows]))
            fy = float(np.mean([r["class_jain_fairness"] for r in rows]))
            marker = "^" if pol.endswith("oracle") else "o"
            ax.scatter(gx, fy, s=75, marker=marker)
            ax.annotate(pol, (gx, fy), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_xlabel("SLO-Compliant Goodput (output tok/s)")
        ax.set_ylabel("Jain Fairness Index across Classes")
        ax.set_title("Goodput vs. Fairness (Heterogeneous)" + tag)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        p = out / "heterogeneous_tradeoff.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate charts from Headroom summary JSON.")
    parser.add_argument("--summary", default="results/sim/summary.json")
    parser.add_argument("--out-dir", default="results/charts")
    args = parser.parse_args()
    paths = generate_charts(args.summary, args.out_dir)
    for p in paths:
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
