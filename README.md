# Headroom

`headroom` is a research-driven LLM inference scheduling, simulation, and benchmarking system for studying how modern scheduling policies behave under constrained GPU memory, heterogeneous reasoning workloads, unpredictable generation lengths, and latency SLOs.

## Research Question

When interactive short requests and long Chain-of-Thought reasoning requests share a memory-constrained GPU, how do classical, phase-aware, memory-headroom, and latency-budget schedulers trade off **SLO-compliant goodput**, **tail latency (TTFT / TTFAT)**, **recomputation overhead**, and **cross-class fairness**?

## Repository Layout

```text
headroom/
  headroom/
    types.py              # Core dataclasses; enforces non-oracle RequestView isolation
    engine/               # Unmodified vLLM AsyncLLMEngine runner (GPU baseline)
    schedulers/           # FCFS, RR, SJF/SRPT (oracle), Skip-Join MLFQ, EDF, LSTF,
                          # Cascade Budget, KV-Cache-Aware, Nested WAIT, PASCAL, Headroom Adaptive
    simulator/            # Discrete-event iteration-level simulator + linear cost calibration
    workloads/            # Deterministic generator (6 workload categories)
    metrics/              # TTFT, TTFAT, TPOT, ITL, P50/95/99, goodput, Jain fairness
    profiling/            # Structured JSONL trace writer + background nvidia-smi monitor
  benchmarks/             # Multi-policy simulation suite & Matplotlib chart generator
  configs/                # Reproducible JSON configs for simulator & GPU baseline
  experiments/            # Machine-readable (ledger.jsonl) & human-readable experiment ledger
  research/               # Literature review & comparison matrix (2022–2026)
  docs/                   # Architecture, ADRs, milestones, technical walkthrough
  scripts/                # Colab GPU smoke test & baseline execution scripts
  tests/                  # Invariant, non-oracle isolation, determinism, & calibration tests
```

## Quick Start (CPU Simulator & Tests)

```bash
pip install -e ".[dev]"
pytest -v
ruff check headroom benchmarks tests scripts

# Run the multi-policy discrete-event simulation benchmark (zero GPU cost)
python benchmarks/run_sim.py --sim-config configs/sim_l4_qwen3_0_6b.json --output-dir results/sim
python benchmarks/plot_results.py --summary results/sim/summary.json --out-dir results/charts
```

## Real GPU Baseline (Google Colab CLI)

```bash
# Smoke test on an ephemeral L4 VM (auto-terminated on exit)
colab run --gpu L4 scripts/colab_smoke_test.py

# Check compute-unit balance and active sessions
colab usage
colab sessions
```

See [`experiments/LEDGER.md`](experiments/LEDGER.md) for measured GPU compute usage and budget rules.

## Documentation

- [`research/literature_review.md`](research/literature_review.md) — Synthesis of Orca, vLLM, Sarathi-Serve, FastServe, Fluid-WAIT, PASCAL, Cascade, OServe, PackServe, and related 2025–2026 papers.
- [`research/comparison_matrix.md`](research/comparison_matrix.md) — Faithful vs. adapted vs. reference status, and oracle vs. realistic distinction.
- [`docs/architecture.md`](docs/architecture.md) — System architecture and scheduler mechanism decomposition.
- [`docs/technical_walkthrough.md`](docs/technical_walkthrough.md) — Deep-dive walkthrough of LLM inference scheduling and trade-offs.
- [`docs/adr/`](docs/adr/) — Architecture Decision Records.
