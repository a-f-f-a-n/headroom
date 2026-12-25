# Milestones

- [x] **M0 — Environment & Repo Setup:** Inspect repo, verify Colab CLI auth (`199.76` CU), scaffold modular package, CI, and experiment ledger.
- [x] **M1 — Literature Review:** Synthesize foundational and 2025–2026 scheduling research and build comparison matrix.
- [x] **M2 — Core Simulator, Policies, Workloads, Metrics:** Discrete-event simulator, 12 interchangeable policies (explicit oracle isolation), 6 deterministic workload categories, metrics & JSONL/CSV IO, Matplotlib chart generator, 35 passing tests, clean ruff lint.
- [x] **M3 — Colab Smoke Test & Unmodified vLLM Baseline:** Verified Tesla T4 (`1.32 CU/hr`), ran unmodified `vLLM 0.35.0` on `Qwen/Qwen3-0.6B` (`0.03 CU` measured; `199.73 CU` remaining), recorded ledger, calibrated simulator cost model.
- [x] **M4 — Baseline Analysis & Headroom Ablation:** Constrained-KV sweep across 11 policies × 6 workloads × 2 seeds (132 runs) + component ablation study of `headroom_adaptive` demonstrating memory reserve & smart victim selection as the dominant drivers.
- [ ] **M5 — Real-GPU Extended Baseline & Scheduler Integration:** Progress to `Qwen/Qwen3-1.7B` baseline, isolated prefill calibration sweep, and direct integration of a headroom/phase-aware scheduling policy inside `vLLM 0.35.0`'s iteration-level scheduler.
