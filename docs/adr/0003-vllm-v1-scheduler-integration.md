# ADR 0003: vLLM 0.35.0 V1 Iteration-Level Scheduler Integration

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

An external HTTP gateway that only reorders incoming requests cannot perform iteration-level scheduling, enforce dynamic KV-cache headroom reserves against running decode growth, or change which active sequence gets preempted when physical KV blocks run out. At the same time, reimplementing vLLM's PagedAttention block tables, prefix-cache refcounting, and `SchedulerOutput` construction would introduce unnecessary correctness risk and diverge from production engine behavior.

Inspection of `vLLM 0.35.0` on Colab (`results/vllm_0_35_inspection.json`) confirmed that `AsyncEngineArgs` exposes:
- `scheduler_cls` (resolved dynamically into `EngineCore`)
- `kv_cache_memory_bytes` (deterministic KV pool sizing for reproducible tight-memory runs)
- `async_scheduling` (set to `False` during experiments for clean synchronous preemption accounting)

## Decision

1. **Subclass `vllm.v1.core.sched.scheduler.Scheduler` via `scheduler_cls`:**
   Pass `scheduler_cls="headroom.engine.vllm_scheduler.HeadroomVLLMScheduler"` and `async_scheduling=False` to `AsyncEngineArgs`.
2. **Pass runtime policy config via environment variables across the `MPClient` → `EngineCore` subprocess boundary:**
   `vLLM 0.35.0` spawns `EngineCore` in a separate process, so each benchmark run executes inside a fresh Python subprocess with `PYTHONPATH`, `HEADROOM_VLLM_POLICY`, `HEADROOM_VLLM_TRACE_PATH`, and `HEADROOM_VLLM_THINK_END_TOKEN_ID` set cleanly. This also guarantees complete GPU VRAM release between runs.
3. **Separate CPU-testable decision core from the thin vLLM wrapper:**
   All policy math (`infer_class_and_slo`, `dynamic_reserve_blocks`, `should_defer_admission`, `can_admit_request`, `score_waiting_request`, `victim_eviction_score`, `select_victim_index`) lives at module scope with zero `vllm` imports, verified on CPU in `tests/test_vllm_scheduler_logic.py`. The `HeadroomVLLMScheduler` class is defined conditionally when `vllm.v1.core.sched.scheduler.Scheduler` is importable.
4. **Hook `schedule(throttle_prefills=False)` and `_preempt_request(...)` without copying KV block-table logic:**
   - **Waiting queue reordering:** Drain and re-insert `self.waiting` through public `pop_request()` / `add_request()` methods so `TalliedRequestQueue` accounting stays exact.
   - **Per-request KV headroom admission:** Evaluate each ordered waiting candidate with `can_admit_request(...)`; park only candidates whose uncached prompt blocks plus safety margin exceed `free_blocks - reserve`, and restore parked items to `self.waiting` inside a `finally:` block. Never park when `len(self.running) == 0` (deadlock safeguard).
   - **Running queue priority + victim selection:** Sort `self.running` in ascending order of `victim_eviction_score(...)` so high-priority/protected sequences occupy index `0` (scheduled first into token budget) and the chosen eviction victim sits at index `-1` (popped first by vLLM's FCFS tail preemption loop).
   - **Preemption telemetry:** Override `_preempt_request` solely to append structured JSONL events (`request_id`, `freed_blocks`, `recomputed_tokens`, `num_output_tokens`, `kv_usage`, `total_blocks`) before delegating to `super()._preempt_request(...)`.
5. **Normalize EngineCore request IDs and filter warmup traffic during trace ingestion:**
   `vLLM 0.35.0` appends `-[0-9a-f]{8}` to `request_id` inside `EngineCore` (e.g., `lng-0007-8ed32512`). `_ingest_trace` strips the trailing suffix via regex and discards `warmup-*` events plus pre-workload step records.

## Consequences

- Zero duplicated PagedAttention/prefix-cache code; `736/736` real-GPU requests completed cleanly with `0` crashes or lost requests across M6.
- Version-pinned to `vLLM 0.35.0`'s internal `Scheduler.schedule(self, throttle_prefills: bool = False)` and FCFS tail-preemption convention (`self.running.pop()`). Upgrading vLLM requires re-running `scripts/colab_inspect_vllm.py`.
- Tracing flushes JSONL on step/preemption boundaries (`fcfs_instrumented` vs `vllm_default_fcfs` difference is reported explicitly in `docs/experimental_report.md`).
