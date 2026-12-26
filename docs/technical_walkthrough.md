# Technical Walkthrough: LLM Inference Scheduling

> Historical M1–M12 material. See [measurement corrections](validation.md) before interpreting SLOs or answer timing.

This document explains how LLM inference works, why scheduling it is fundamentally harder than classic CPU scheduling, how each policy in `headroom` works, how `HeadroomVLLMScheduler` integrates with `vLLM 0.35.0`, and how to defend the engineering trade-offs in technical interviews.

## 1. How Autoregressive LLM Inference Works

Serving a decoder-only transformer splits every request into two distinct phases:

1. **Prefill:** Processes all prompt tokens in parallel through the transformer layers, computing and storing their key/value tensors (the **KV cache**) and emitting the first output token. Prefill is **compute-bound** (high arithmetic intensity).
2. **Decode:** Generates one output token per iteration, attending to all cached keys/values plus the new token, and appending one new KV vector per layer. Decode is **memory-bandwidth-bound** (dominated by reading model weights and KV cache from HBM).

### KV Cache Memory Growth (Exact Qwen3 Byte Math)

For grouped-query attention (GQA), each token stores `2 × L × H_kv × d × b` bytes across `L` layers, `H_kv` KV heads, head dimension `d`, and element width `b` (2 bytes for BF16/FP16). For `Qwen3-0.6B` and `Qwen3-1.7B` (`L=28`, `H_kv=8`, `d=128`, `b=2`):

```text
2 * 28 * 8 * 128 * 2 = 114,688 bytes/token = 112 KiB/token
64-token PagedAttention block = 64 * 112 KiB = 7.00 MiB (+ metadata ≈ 7.17 MiB observed on vLLM 0.35.0)
460 MB budget / 7.17 MiB ≈ 62 blocks = 3,968 total KV tokens
```

Unlike a traditional web request whose RAM is known up front, an LLM request's memory footprint grows **linearly with every generated token** (`prompt_len + generated_len`). On a single GPU, overcommitting KV blocks forces **preemption** (dropping KV blocks and recomputing later, or swapping over PCIe); undercommitting leaves GPU bandwidth idle.

## 2. Why Continuous Batching & Roofline Amortization Matter

Static batching waits for the longest sequence in a batch to finish. Iteration-level scheduling (continuous batching, Orca / vLLM) returns control to the scheduler after *every* forward step: finished requests release KV blocks immediately, new requests join mid-flight, and chunked prefill (Sarathi-Serve) mixes prompt slices with decode tokens.

**Sim-vs-real roofline lesson:** On a single Tesla T4 running `Qwen3-0.6B`, batch=1 decode takes `~10.5 ms/tok` (`95 tok/s`). If you naively model a batch of `B` decodes as `B × 10.5 ms` (as our initial linear simulator does), you predict `~62–73 tok/s` under concurrency — yet real `vLLM 0.35.0` delivers **`266–297 tok/s`** (`~4.3×` faster!) because reading model weights from HBM once per iteration is amortized across all `B` sequences in the batch.

## 3. Why Reasoning Models Make Scheduling Harder

Hybrid reasoning models (Qwen3 `enable_thinking=True`, DeepSeek-R1) introduce:
1. **Heavy-tailed unknown output lengths:** Identical prompt lengths yield wildly varying outputs (e.g., `463` to `768+` tokens in W1).
2. **Asymmetric phase sensitivity (PASCAL insight):** Delaying or preempting internal reasoning (before token ID `151668`, `</think>`) stretches **Time-to-First-Answer-Token (TTFAT)** when the user sees nothing; once answering begins, sensitivity shifts to steady **TPOT / ITL**.
3. **Special-token gotcha:** `vLLM` strips special tokens from `out.text` under default `skip_special_tokens=True`, so `"</think>" in out.text` silently fails. Always track `</think>` via `out.token_ids` (`151668`).

## 4. `headroom` Policy Decomposition

Every policy subclasses `SchedulerPolicy` (`headroom/schedulers/base.py`) separating:

| Mechanism | Method | Role |
| --- | --- | --- |
| Request ordering | `order_waiting`, `order_running_for_batch` | Priority among ready requests |
| Admission control | `can_admit`, `admission_block_reserve` | Proactive KV headroom buffer before overflow |
| Batch construction | `build_batch` | Decode-first stall-free + chunked prefill budget |
| Preemption victim | `select_preemption_victim` | Which running request to evict when KV is full |
| Online estimator | `estimate_output_tokens`, `on_request_complete` | Class-level EWMA (no future-length leakage) |

All 12 simulator policies (`fcfs`, `rr`, `sjf_oracle`, `srpt_oracle`, `skip_join_mlfq`, `edf`, `lstf`, `cascade_budget`, `kv_cache_aware`, `nested_wait`, `pascal_phase`, `headroom_adaptive`) enforce strict non-oracle isolation (`oracle_target_output_tokens=None` unless `oracle=True`).

## 5. `vLLM 0.35.0` V1 Scheduler Internals & Integration

Inspecting `vllm.v1.core.sched.scheduler.Scheduler` revealed:
- `Scheduler.schedule(self, throttle_prefills: bool = False)` schedules `self.running` from index `0` forward, then admits from `self.waiting`.
- Under `SchedulingPolicy.FCFS`, when `kv_cache_manager.allocate_slots(...)` returns `None`, vLLM preempts from the **tail** (`self.running.pop()`).
- `_preempt_request(request, timestamp, drop_stale_output)` frees KV blocks, resets `num_computed_tokens=0`, increments `request.num_preemptions`, and prepends the request to `self.waiting`.
- `self.waiting` may be wrapped in `TalliedRequestQueue`, so `HeadroomVLLMScheduler` drains and re-adds via `pop_request()` / `add_request()` instead of mutating an internal `deque`.
- Per-request KV headroom admission parks only waiting candidates whose uncached prompt blocks exceed `free_blocks - reserve`, restoring them in `finally:` (and never parking when `len(self.running) == 0`).
- Inside `EngineCore`, vLLM appends a random `-[0-9a-f]{8}` suffix to `request_id`; `_ingest_trace()` strips it via regex and ignores `warmup-*` records.

See [`docs/adr/0003-vllm-v1-scheduler-integration.md`](adr/0003-vllm-v1-scheduler-integration.md) for full details.

## 6. Interview Defense Guide (Grounded in Measured Findings)

- **Why didn't you just reorder requests in an API proxy?**
  An external proxy cannot observe live KV block occupancy, cannot defer a 15-block prompt while allowing a 1-block interactive request in mid-batch, and cannot change which running request gets preempted under memory exhaustion.
- **Why did `nested_wait` beat `headroom_adaptive` on `Qwen3-1.7B` (`54.2%` vs `33.3%` SLO, `96.2` vs `45.8` goodput)?**
  `headroom_adaptive` used a fixed `est_decode_tok_s=100` prior (accurate for `0.6B`, 2× optimistic for `1.7B`'s `~50 tok/s`) plus a `20%` max reserve and `6.0s` aging override that promoted stalled long-context prompts ahead of salvageable short/reasoning work. Simpler memory-headroom admission + smaller-prompt ordering + productive victim selection generalized better across model scales.
- **What did real-GPU testing catch that simulation missed?**
  Three things: (1) linear batch=1 decode slopes underestimate concurrent batch throughput by ~4.3× due to weight-read bandwidth amortization; (2) all-or-nothing waiting parking + linear victim penalty caused a 4× eviction thrash loop on a single 935-token prompt (`lng-0008` in M5-D), solved by per-request admission + exponential repeat-preemption protection (`2.5 ** preempts`), cutting W1 preemptions `19.5 → 11.5`; (3) `vLLM 0.35.0` strips `</think>` from `out.text` and appends `-[0-9a-f]{8}` to `request_id`.
- **How did you ensure schedulers weren't cheating?**
  Oracle policies are quarantined behind `oracle=True` with unit tests verifying `RequestView` hides future lengths from realistic policies, and an automated equivalence audit across all 7 M6 workload/seed groups verified `0.00%–3.78%` max mean output-length delta.
- **When does adaptive scheduling NOT help?**
  Under unconstrained low load (`W4`, `0.7 rps`: `235.2–237.2 tok/s`, `0` preemptions) or zero-preemption shared-prefix load (`W3`: `122.1 tok/s`, `90.8%` cache hit rate). Bypassing reserves below 50% KV occupancy keeps overhead negligible.

## 7. Key Invariants Verified in CI (`51/51` pytest, `ruff` clean)

1. No request is silently lost; every request terminates uniquely as `completed` or cleanly `failed` (`kv_capacity_exceeded`).
2. Peak KV occupancy never exceeds `1.0` (including the first output token emitted at the end of a prompt's final prefill chunk).
3. Non-oracle policies always receive `oracle_target_output_tokens=None` and `oracle_reasoning_tokens=None`.
4. Preempted requests accumulate `recomputed_tokens` and resume without duplicate completions.
5. `can_admit_request` and `should_defer_admission` never block when `num_running == 0` (deadlock safeguard).
6. Trace ingestion normalizes `-[0-9a-f]{8}` suffixes and filters `warmup-*` records.
7. Diverse corpus prompts share zero 32-word opening prefixes; `RidgeOutputLengthPredictor` deduplicates `(model, mode, seed, request_id)` before cross-validation.

## 8. Extended Depth (M9–M12): Roofline Modeling, Self-Calibration, Offloading, & Length Prediction

- **Roofline batch amortization:** Why did our linear simulator miss throughput by `75.38%`? Decode is HBM-weight-bandwidth-bound at small `B`: `Qwen3-0.6B` on T4 reads ~1.2 GB of FP16 weights once per step whether `B=1` (`8.10 ms`, `123.5 tok/s`) or `B=32` (`23.45 ms`, `1,364.4 tok/s`). Modeling `max(weight_read_ms, prefill_ms) + decode_marg * B + attn_ms * (B*L/1000)` cut 27-run replay error to **`19.81%`** and recovered matching KV-scan slopes (`2.67` vs `2.88 ms/1kKV`) across `0.6B` and `1.7B` — proving the model captures real hardware physics.
- **Online self-calibration (`headroom_adaptive_v2`):** Instead of hardcoding `est_decode_tok_s=100` (2× optimistic on `1.7B`), v2 tracks live pure-decode step durations (`1 / dt`) via EWMA, replaces flat `6.0s` aging with `max(2.5, 0.55 * e2e_slo_s)`, keeps a tighter base reserve (`0.14`) boosted only under active preemption pressure, and tie-breaks smaller prompts under `>= 78%` KV occupancy. This recovered `+12.5 pp` SLO on `1.7B` W5, matched `nested_wait` on `regime_shift` (`91.7%` SLO, `235.2` goodput), and cut `Qwen3-4B` natural-KV interactive median TTFT **`6.8×`** (`21.06s → 3.08s`) and reasoning **`4.2×`** (`18.28s → 4.34s`).
- **Pre-allocation cache-hit measurement:** Querying `get_num_cached_tokens(req)` *after* `super().schedule()` counted newly allocated prompt blocks as cache hits (`~90%` false positives in M6 W1/W5). Always read `NewRequestData.num_computed_tokens` or `get_computed_blocks()` pre-allocation.
- **Offload vs. recompute physics on T4 PCIe:** Because prefill attention is $O(L^2)$ while PCIe transfer is $O(L)$, T4 PCIe round-trip (`~13.1 GB/s` D2H, `~12.3 GB/s` H2D) beats recompute across all tested lengths (`13.1×` at `L=128`, `37.8×` at `L=4096` for `0.6B`). In `vLLM 0.36.0`, `kv_offloading_size` acts as a hash-keyed prefix-cache tier rather than live preemption swap when `enable_prefix_caching=False`, explaining why end-to-end gain on unique single-turn prompts was flat.
- **Why output-length prediction gave only `+3.7%` inside `headroom_adaptive_v2`:** A pure-NumPy ridge regressor on `308` deduplicated real prompts reached `MAE=30.65` tok and `rho=0.9112` in `0.73 µs`, yet even a perfect oracle (`σ=0.00`) inside `v2` barely beat class EWMA (`65.0` vs `62.7 tok/s` goodput). Class-level priors + SLO-proportional aging already handle uncertainty; exact lengths matter primarily when driving aggressive SRPT preemption (`srpt_oracle` hit `50.3%` SLO via `156.4` preemptions).

See [`docs/adr/0004-roofline-calibration-and-adaptive-v2.md`](adr/0004-roofline-calibration-and-adaptive-v2.md).
