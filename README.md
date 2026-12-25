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

Key takeaway: on stationary constrained workloads (`W1`, `W5`, `M10-A`), **simple KV-headroom admission + productive victim selection (`nested_wait`)** remains hard to beat. Fixing `headroom_adaptive`'s static priors in **`headroom_adaptive_v2`** (online EWMA speed estimation + SLO-proportional aging + preemption-reactive reserve) recovered `+12.5 pp` SLO on `Qwen3-1.7B` W5 (`33.3% → 45.8%`, `0/24` output diffs), matched `nested_wait` on non-stationary `regime_shift` (`91.7%` SLO, highest goodput `235.2 tok/s` vs `fcfs` `69.4%`), and delivered **`6.8×` lower interactive median TTFT (`21.06s → 3.08s`)** and **`4.2×` lower reasoning median TTFT (`18.28s → 4.34s`)** on **`Qwen/Qwen3-4B` natural 512-block KV pressure** (no artificial cap, `0/20` output diffs). Upgrading the CPU simulator to a sweep-calibrated **roofline batch-amortized model** cut 27-run sim-vs-real throughput error from **`75.38% → 19.81%`**.

Total GPU compute spent across **all milestones (M1–M12)**: **`2.36 CU`** (`197.40 CU` remaining, `0` active sessions).

## Repository Layout

```text
headroom/
  headroom/
    types.py              # Core dataclasses; enforces non-oracle RequestView isolation
    engine/               # vLLM 0.35/0.36 runner + HeadroomVLLMScheduler (v1 & v2 + cache fix)
    schedulers/           # 13 interchangeable policies + pure-NumPy ridge output predictor
    simulator/            # Discrete-event simulator + linear & roofline calibration
    workloads/            # Synthetic generator (7 modes) + 32-domain zero-overlap corpus
    metrics/              # TTFT, TTFAT, TPOT, ITL, P50/95/99, goodput, Jain fairness
    profiling/            # Structured JSONL trace writer + background nvidia-smi monitor
  benchmarks/             # Sim sweeps, fidelity replay, extended studies, Matplotlib charts
  configs/                # Reproducible JSON configs (linear & roofline T4 0.6B/1.7B)
  experiments/            # Machine-readable (ledger.jsonl) & human-readable experiment ledger
  research/               # Literature review & comparison matrix (2022–2026)
  docs/                   # Experimental report, ADRs (0001–0004), milestones, walkthrough
  scripts/                # Colab baseline/sweep/matrix/offload scripts & diagnose_trace.py CLI
  results/                # Raw JSON/JSONL records, traces, diagnostics, & 13+ PNG charts
  tests/                  # Invariant, scheduler logic, observability, & predictor tests (51)
```

## Quick Start

```bash
pip install -e ".[dev]"
PYTHONPATH=. pytest -v
ruff check headroom benchmarks tests scripts

# CPU simulation sweep, roofline replay, M11 predictor/regime studies & charts
PYTHONPATH=. python3 benchmarks/run_sim.py --sim-config configs/sim_constrained_kv.json --output-dir results/sim --num-requests 60 --arrival-rate 5.0 --seeds 42 43
PYTHONPATH=. python3 benchmarks/replay_sim_fidelity.py --matrix-dir results/gpu_m6 --sim-cfg-06b configs/sim_t4_qwen3_0_6b_roofline.json --sim-cfg-17b configs/sim_t4_qwen3_1_7b_roofline.json --out results/gpu_m9/sim_vs_real_fidelity_roofline.json
PYTHONPATH=. python3 benchmarks/run_extended_sim_studies.py
PYTHONPATH=. python3 benchmarks/plot_extended.py
```

## Documentation

- [`docs/experimental_report.md`](docs/experimental_report.md) — Full M5–M12 findings, real-GPU tables, roofline fidelity, offloading crossover, `Qwen3-4B` natural KV results, predictor study, and negative results.
- [`docs/technical_walkthrough.md`](docs/technical_walkthrough.md) — Deep dive on LLM inference, Qwen3 KV byte math, roofline batch amortization, `vLLM` internals, and interview defense Q&A.
- [`docs/adr/0003-vllm-v1-scheduler-integration.md`](docs/adr/0003-vllm-v1-scheduler-integration.md) & [`docs/adr/0004-roofline-calibration-and-adaptive-v2.md`](docs/adr/0004-roofline-calibration-and-adaptive-v2.md) — Scheduler integration, roofline model, online self-calibration, and `cached_tokens` fix.
- [`research/literature_review.md`](research/literature_review.md) & [`research/comparison_matrix.md`](research/comparison_matrix.md) — Synthesis of Orca, vLLM, Sarathi-Serve, FastServe, Fluid-WAIT, PASCAL, Cascade, OServe, PackServe, and 2025–2026 papers.
- [`experiments/LEDGER.md`](experiments/LEDGER.md) — Complete Colab GPU compute ledger.
- [`results/charts/observability/`](results/charts/observability/) & [`results/charts/extended/`](results/charts/extended/) — 13 programmatic PNG charts generated strictly from raw artifacts.
