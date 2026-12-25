# Headroom

`headroom` is a research-driven LLM inference scheduling, simulation, and benchmarking system for studying how modern scheduling policies behave under constrained GPU memory, heterogeneous reasoning workloads, unpredictable generation lengths, and latency SLOs.

## Research Question

When interactive short requests, long-context prompts, and Chain-of-Thought reasoning requests share a memory-constrained GPU, how do classical, phase-aware, memory-headroom, and adaptive schedulers trade off **SLO-compliant goodput**, **tail latency (TTFT / TTFAT)**, **recomputation overhead**, and **cross-class fairness**?

## Real-GPU Highlights (`vLLM 0.35.0`, Tesla T4, `460 MB` KV = 62 blocks)

Measured across **27 controlled runs (`736/736` completed, `0` failures)** — see [`docs/experimental_report.md`](docs/experimental_report.md) for full tables, `mean ± std`, per-class breakdowns, and negative results:

| Workload / Model | Policy | SLO% | TTFT P50 | Goodput (tok/s) | Fairness | Preemptions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **W1** `mc` / `Qwen3-0.6B` (2 seeds) | `fcfs_instrumented` | `70.3±7.8%` | `5.53±0.73s` | `219.8±15.7` | `0.865±0.085` | `19.5±0.5` |
| **W1** `mc` / `Qwen3-0.6B` (2 seeds) | `pascal_phase` | `57.8±4.7%` | `0.10±0.04s` | `205.5±19.8` | `0.752±0.039` | `17.0±1.0` |
| **W1** `mc` / `Qwen3-0.6B` (2 seeds) | `nested_wait` | **`73.4±1.6%`** | `1.50±0.26s` | **`245.9±6.9`** | **`0.934±0.044`** | `14.0±0.0` |
| **W1** `mc` / `Qwen3-0.6B` (2 seeds) | `headroom_adaptive` | `67.2±10.9%` | `1.96±0.31s` | `224.4±31.2` | `0.888±0.049` | **`11.5±0.5`** |
| **W5** `mc` / `Qwen3-1.7B` (seed 42) | `fcfs_instrumented` | `45.8%` | `14.02s` | `63.2` | `0.811` | `15` |
| **W5** `mc` / `Qwen3-1.7B` (seed 42) | `nested_wait` | **`54.2%`** | **`0.75s`** | **`96.2`** | `0.830` | **`7`** |
| **W5** `mc` / `Qwen3-1.7B` (seed 42) | `headroom_adaptive` | `33.3%` | `3.13s` | `45.8` | **`0.896`** | `12` |

Key takeaway: on real hardware, **simple KV-headroom admission + productive victim selection (`nested_wait`)** generalized better across model scales than the multi-signal `headroom_adaptive` heuristic (`+52.2%` goodput and `−53.3%` preemptions vs FCFS on `Qwen3-1.7B`), while `headroom_adaptive` achieved the largest preemption cuts on `Qwen3-0.6B` (`−41%` on W1, `−75%` on bursty W2 s42). Total GPU compute spent across the entire project: **`1.20 CU`** (`198.56 CU` remaining, `0` active sessions).

## Repository Layout

```text
headroom/
  headroom/
    types.py              # Core dataclasses; enforces non-oracle RequestView isolation
    engine/               # vLLM 0.35.0 runner + HeadroomVLLMScheduler (scheduler_cls)
    schedulers/           # 12 interchangeable simulator policies (explicit oracle flag)
    simulator/            # Discrete-event simulator + outlier-robust calibration
    workloads/            # Deterministic generator (6 workload categories)
    metrics/              # TTFT, TTFAT, TPOT, ITL, P50/95/99, goodput, Jain fairness
    profiling/            # Structured JSONL trace writer + background nvidia-smi monitor
  benchmarks/             # Sim sweep, fidelity replay, calibrated ablations, Matplotlib charts
  configs/                # Reproducible JSON configs (incl. T4-calibrated 0.6B & 1.7B)
  experiments/            # Machine-readable (ledger.jsonl) & human-readable experiment ledger
  research/               # Literature review & comparison matrix (2022–2026)
  docs/                   # Experimental report, ADRs (0001–0003), milestones, walkthrough
  scripts/                # Colab inspection/baseline/matrix scripts & diagnose_trace.py CLI
  results/                # Raw JSON/JSONL records, traces, diagnostics, & generated PNG charts
  tests/                  # Invariant, scheduler logic, observability, & calibration tests (42)
```

## Quick Start

```bash
pip install -e ".[dev]"
PYTHONPATH=. pytest -v
ruff check headroom benchmarks tests scripts

# CPU simulation sweep & calibrated ablations (zero GPU cost)
PYTHONPATH=. python3 benchmarks/run_sim.py --sim-config configs/sim_constrained_kv.json --output-dir results/sim --num-requests 60 --arrival-rate 5.0 --seeds 42 43
PYTHONPATH=. python3 benchmarks/run_calibrated_ablations.py --sim-config configs/sim_t4_qwen3_0_6b_calibrated.json --out results/sim/calibrated_ablations.json --seeds 42 43 44 --arrival-rate 0.35

# Diagnostics & observability charts from raw M6 traces
PYTHONPATH=. python3 scripts/diagnose_trace.py --matrix-dir results/gpu_m6 --out-json results/gpu_m6/diagnostics.json
PYTHONPATH=. python3 benchmarks/plot_observability.py --matrix-dir results/gpu_m6 --fidelity results/gpu_m6/sim_vs_real_fidelity.json --ablations results/sim/calibrated_ablations.json --out-dir results/charts/observability
```

## Documentation

- [`docs/experimental_report.md`](docs/experimental_report.md) — Full M5–M7 findings, real-GPU tables, fidelity analysis, negative results, and reproduction commands.
- [`docs/technical_walkthrough.md`](docs/technical_walkthrough.md) — Deep dive on LLM inference, Qwen3 KV byte math, `vLLM 0.35.0` internals, and interview defense Q&A.
- [`docs/adr/0003-vllm-v1-scheduler-integration.md`](docs/adr/0003-vllm-v1-scheduler-integration.md) — How `HeadroomVLLMScheduler` hooks `vLLM 0.35.0` cleanly without duplicating block-table code.
- [`research/literature_review.md`](research/literature_review.md) & [`research/comparison_matrix.md`](research/comparison_matrix.md) — Synthesis of Orca, vLLM, Sarathi-Serve, FastServe, Fluid-WAIT, PASCAL, Cascade, OServe, PackServe, and 2025–2026 papers.
- [`experiments/LEDGER.md`](experiments/LEDGER.md) — Complete Colab GPU compute ledger.
- [`results/charts/observability/`](results/charts/observability/) — 7 programmatic charts covering timelines, policy comparisons, class breakdowns, low-load checks, goodput-vs-fairness, fidelity, and ablations.
