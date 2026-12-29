"""Aligned step and request diagnostics for the separate 510 parcel pair."""

import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks.analysis.deadlines import read
from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.simulation.mixed import V2
from benchmarks.simulation.mixed_sensitivity import simulate
from benchmarks.simulation.sweep import write


def probe(root):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    jobs = {
        p["policy"]: (k, sorted(rows, key=lambda r: r.arrival_time_s))
        for k, p, rows in read(root, "parcel")
    }
    _, base = jobs[V2]
    specs = _records_to_specs(base)
    replays = []
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.3), layout="constrained")
    with ZipFile(root / "artifacts.zip") as z:
        for policy, color, name in [
            (V2, "#00655e", "Adaptive v2"),
            ("adaptive_v3", "#a6481c", "Adaptive v3"),
        ]:
            key, rows = jobs[policy]
            for a, b in zip(base, rows, strict=True):
                if (a.request_id, a.arrival_time_s, a.metadata["output_ids"]) != (
                    b.request_id,
                    b.arrival_time_s,
                    b.metadata["output_ids"],
                ):
                    raise ValueError("Expected matched parcel pair")
            with z.open(key + "/trace.jsonl") as f:
                events = list(map(json.loads, f))
            init = next(e for e in events if e["event"] == "init")
            steps = [e for e in events if e["event"] == "step"]
            axes[0].step(
                [e["time_s"] for e in steps],
                [e["num_running"] for e in steps],
                where="post",
                lw=1.1,
                color=color,
                label=name,
            )
            axes[1].scatter(
                [r.arrival_time_s for r in rows],
                [r.tpot_s / r.tpot_slo_s for r in rows],
                s=11,
                alpha=0.8,
                color=color,
            )
            for factor in (1, 0.65):
                replays.append(
                    simulate(specs, policy, init["total_blocks"], init["block_size"], factor)
                )
    axes[0].legend(frameon=False, ncols=2, loc="upper left", fontsize=9)
    axes[0].set(xlabel="Scheduler time, including warmup (s)", ylabel="Active requests")
    axes[1].axhline(1, linestyle="--", color="#526376", lw=1)
    axes[1].set(xlabel="Intended arrival after warmup (s)", ylabel="Token time / target")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.tick_params(length=0, pad=5, labelsize=9)
    fig.savefig("experiments/parcel_probe.png", dpi=180)
    plt.close(fig)
    return replays


if __name__ == "__main__":
    write(Path("experiments/parcel_probe.csv"), probe(Path("results/gpu_paced")))
