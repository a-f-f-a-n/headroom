# Milestones

- [x] **M0 — Environment & Repo Setup:** Inspect repo, verify Colab CLI auth (`199.76` CU), scaffold modular package, CI, and experiment ledger.
- [x] **M1 — Literature Review:** Synthesize foundational and 2025–2026 scheduling research and build comparison matrix.
- [x] **M2 — Core Simulator, Policies, Workloads, Metrics:** Discrete-event simulator, 12 interchangeable policies (explicit oracle isolation), 6 deterministic workload categories, metrics & JSONL/CSV IO, Matplotlib chart generator, 35 passing tests, clean ruff lint.
- [ ] **M3 — Colab Smoke Test & Unmodified vLLM Baseline:** Run L4 smoke test, run Qwen3-0.6B (then Qwen3-1.7B) baseline on Colab, record CU consumption in ledger, calibrate simulator.
- [ ] **M4 — Baseline Analysis & Headroom Ablation:** Analyze simulated + real-GPU bottlenecks, run ablation studies on `headroom_adaptive` toggles, document negative results and trade-offs.
- [ ] **M5 — Real-GPU Scheduler Integration:** Integrate at least one research-inspired scheduling decision directly into vLLM's iteration-level scheduler on a pinned version and validate against unmodified vLLM.
