# Technical Walkthrough: LLM Inference Scheduling

This document explains how LLM inference works, why scheduling it is fundamentally harder than classic CPU scheduling, how each policy in `headroom` works, and the engineering trade-offs involved.

## 1. How Autoregressive LLM Inference Works

Serving a decoder-only transformer splits every request into two distinct phases:

1. **Prefill:** Processes all prompt tokens in parallel through the transformer layers, computing and storing their key/value tensors (the **KV cache**) and emitting the first output token. Prefill is **compute-bound** (high arithmetic intensity).
2. **Decode:** Generates one output token per iteration, attending to all cached keys/values plus the new token, and appending one new KV vector per layer. Decode is **memory-bandwidth-bound** (dominated by reading model weights and KV cache from HBM).

### KV Cache Memory Growth

For standard/grouped-query attention (e.g., Qwen3), each token stores `2 × L × H_kv × d × b` bytes across `L` layers, `H_kv` KV heads, head dimension `d`, and element width `b` (2 bytes for BF16).

Unlike a traditional web request whose RAM is known up front, an LLM request's memory footprint grows **linearly with every generated token** (`prompt_len + generated_len`). On a single GPU:

- Overcommitting KV blocks forces **preemption** (dropping KV blocks and recomputing later, or swapping over PCIe).
- Undercommitting leaves GPU compute/bandwidth idle and hurts throughput.

## 2. Why Continuous Batching Matters

Static batching (pre-Orca) waits for the longest sequence in a batch to finish before starting new requests. Iteration-level scheduling (continuous batching, Orca / vLLM) returns control to the scheduler after *every* forward step:

- Finished requests release their KV blocks immediately.
- New requests can enter the batch mid-flight.
- **Chunked prefill** (Sarathi-Serve) slices long prompts into bounded token budgets and packs them alongside active decode tokens so prefill does not stall ongoing generation.

## 3. Why Reasoning Models Make Scheduling Harder

Hybrid reasoning models (such as Qwen3 with `enable_thinking=True` or DeepSeek-R1) introduce two compounding effects:

1. **Heavy-tailed unknown output lengths:** Two prompts of identical length can produce 50 tokens or 2,000+ tokens. Without knowing the future output length at arrival, Shortest-Remaining-Processing-Time (SRPT) is impossible.
2. **Asymmetric phase sensitivity (PASCAL insight):**
   - During the **reasoning phase** (before `</think>`), blocking or preempting stretches **Time-to-First-Answer-Token (TTFAT)**—the user sees nothing.
   - During the **answering phase** (after `</think>`), the user is already reading output, so sensitivity shifts to steady **Time-per-Output-Token (TPOT)** / **Inter-Token Latency (ITL)**.

## 4. How `headroom` Decomposes Scheduling

Every policy subclasses `SchedulerPolicy` (`headroom/schedulers/base.py`) with clean, orthogonal mechanisms:

| Mechanism | Method | Role |
| --- | --- | --- |
| Request ordering | `order_waiting`, `order_running_for_batch` | Priority among ready requests |
| Admission control | `can_admit`, `admission_block_reserve` | Proactive KV headroom buffer before overflow |
| Batch construction | `build_batch` | Decode-first stall-free + chunked prefill budget |
| Preemption victim | `select_preemption_victim` | Which running request to evict when KV is full |
| Online estimator | `estimate_output_tokens`, `on_request_complete` | Class-level EWMA (no future-length leakage) |

### Implemented Policies

- **`fcfs` (Baseline):** Arrival order with LIFO preemption victim (matches unmodified vLLM default). Simple and starvation-free, but vulnerable to head-of-line (HoL) blocking when a long reasoning request precedes short interactive requests.
- **`rr` (Round-Robin):** Orders by least-recently-run / quantum used. Reduces HoL blocking at the cost of extra switching/latency spread.
- **`sjf_oracle` / `srpt_oracle` (Oracle Upper Bounds):** Explicitly flagged `oracle=True`. They access ground-truth `target_output_tokens` strictly to measure the *cost of length uncertainty*.
- **`skip_join_mlfq` (FastServe adaptation):** Uses known prompt length to skip-join arriving requests into the highest queue whose quantum covers their prefill cost; demotes as total tokens grow; promotes long-waiting requests to prevent starvation.
- **`edf` (Earliest Deadline First):** Orders by `arrival_time + e2e_slo`. Effective when deadlines reflect true urgency, weak when a long overdue request blocks many short salvageable ones.
- **`lstf` (Least Slack Time First):** Uses *estimated* remaining service time (non-oracle) to compute slack `(deadline - now) - est_remaining`.
- **`cascade_budget` (Cascade adaptation):** Continuously computes `budget = SLO - elapsed - est_remaining * margin`. Prioritizes **smallest positive budget** (salvageable) ahead of deeply overdue requests, with an aging tier for fairness.
- **`kv_cache_aware`:** Scores requests by prefix-cache hit ratio plus age, cutting redundant prefill on shared-prefix workloads.
- **`nested_wait` (Fluid-Guided adaptation):** Adds a KV safety reserve that scales up under high occupancy (`>= 0.78`) and an estimated decode-growth cushion, plus productive victim selection (`kv_blocks / (1 + 0.05 * generated_tokens)`).
- **`pascal_phase` (PASCAL single-GPU adaptation):** Prioritizes reasoning-phase requests (up to a demotion token cap) and interactive prefills over answering-phase requests; prefers evicting answering/demoted requests during KV pressure.
- **`headroom_adaptive`:** Combines dynamic occupancy-scaled memory reserve, latency-budget urgency, phase awareness, prefix-cache bonus, aging tier, and anti-thrash victim selection—each controlled by an independent boolean flag for ablation studies.

## 5. Key Invariants Verified in CI

1. No request is silently lost; every request terminates uniquely as `completed` or cleanly `failed` (e.g., `kv_capacity_exceeded`).
2. Peak KV occupancy never exceeds `1.0` (including the first output token emitted at the end of a request's final prefill chunk).
3. Non-oracle policies always receive `oracle_target_output_tokens=None` and `oracle_reasoning_tokens=None`.
4. Preempted requests accurately accumulate `recomputed_tokens` and resume without duplicating completions.
5. Admit-then-evict livelock is prevented by backing out newly admitted requests before preempting established running work.
