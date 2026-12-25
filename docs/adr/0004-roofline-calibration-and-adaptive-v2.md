# ADR 0004: Roofline Calibration, `headroom_adaptive_v2`, and Pre-Admission Cache Telemetry

- **Status:** Accepted
- **Date:** 2026-12-25
- **Milestones:** M9–M12

## Context

Three concrete findings emerged from the M6 real-GPU matrix (`27` runs on Tesla T4, `vLLM 0.35.0`):

1. **Linear batch-1 decode cost model underpredicted concurrent GPU throughput by ~4.3× (`75.38%` mean relative error).** Replaying M6 traces with `dt = step_overhead + prefill_slope * P + decode_slope * B` treated HBM weight reads as additive per decoded sequence rather than amortized across the batch.
2. **Static priors broke `headroom_adaptive` (v1) across model scales.** On `Qwen3-1.7B` (W5), `est_decode_tok_s=100.0` (tuned for `0.6B`) was ~2× optimistic, `max_reserve_frac=0.20` throttled batching, and flat `starvation_threshold_s=6.0` promoted 22s-SLO `long_context` prompts ahead of salvageable short/reasoning requests (`33.3%` SLO / `45.8` goodput vs `nested_wait` `54.2%` / `96.2`).
3. **Post-allocation `cached_tokens` telemetry bug.** `HeadroomVLLMScheduler.schedule()` called `self.kv_cache_manager.get_num_cached_tokens(req)` *after* `super().schedule()`. By then, `allocate_slots()` had already materialized blocks for newly admitted prompts, falsely reporting `~90%` prefix-cache hit ratios on unseen W1 and W5 prompts.

Additionally, M10 tested `vLLM 0.36.0`'s native CPU KV offloading API (`kv_offloading_size`, `kv_offloading_backend="native"`) against recompute-based preemption and measured raw T4 PCIe round-trip bandwidth (`~13.1 GB/s` D2H, `~12.3 GB/s` H2D).

## Decisions

1. **Add backwards-compatible roofline step timing (`batch_model="roofline"`):**
   ```text
   dt = step_overhead_s
      + max(weight_read_ms * 1e-3, prefill_ms_per_token * 1e-3 * num_prefill_tokens)
      + decode_marginal_ms_per_token * 1e-3 * num_decode_tokens
      + attn_ms_per_1k_kv_tokens * 1e-3 * (total_kv_tokens_in_batch / 1000)
      + pd_interference_s_per_prefill_tok * num_prefill_tokens   (if mixed)
   ```
   Fit `(weight_read_ms, decode_marginal_ms_per_token, attn_ms_per_1k_kv_tokens)` via pure-NumPy non-negative least squares on an 18-point `(B, L)` pure-decode sweep (`B ∈ {1..32}`, `L ∈ {128, 512, 1024}`). Retain `"linear"` as a selectable mode for reproducibility.

2. **Add `headroom_adaptive_v2` alongside v1 (preserving v1 intact for comparisons):**
   - **Online self-calibration (`OnlineEngineTelemetry`):** EWMA estimates of live pure-decode per-request throughput (`ewma_decode_tok_s`, clamped `[5, 250]`), prefill throughput (`ewma_prefill_tok_s`), and per-class output lengths updated on request completion.
   - **SLO-proportional starvation aging:** Tier-0 trigger at `max(2.5, 0.55 * e2e_slo_s)` (`2.75s` interactive, `12.1s` long-context, `15.4s` reasoning) instead of flat `6.0s`.
   - **Preemption-reactive reserve:** Lower base reserve (`max_reserve_frac=0.14`) plus `preempt_reserve_boost=0.06 * min(1.0, preempt_pressure / 2.0)` only while recent preemptions persist.
   - **High-KV prompt-size tie-breaker:** Penalizes large uncached prompts inside Tier-1 when `kv_usage >= 0.78`.
   - **Optional `output_predictor` callable** in the simulator class (`HeadroomAdaptiveV2Policy`) for controlled non-oracle prediction studies.

3. **Capture true prefix-cache hits pre-allocation:**
   - Return `0` immediately when `enable_prefix_caching=False`.
   - For `"admit"` events, prefer `NewRequestData.num_computed_tokens` (captured before `_update_after_schedule()`) or a pre-`super().schedule()` `kv_cache_manager.get_computed_blocks(req)` lookup, cached per active request ID in `_hr_admit_cached_tokens`.
   - Never call `get_num_cached_tokens(req)` after `allocate_slots()`.

4. **Document vLLM native offload vs. PCIe reality:**
   - Raw PCIe round-trip (`D2H+H2D`) on T4 beats full prefill recompute at every measured context length (`13.1×` at `L=128`, `37.8×` at `L=4096` for `0.6B`; `42.2×` at `L=4096` for `1.7B`).
   - However, `vLLM 0.36.0`'s native `kv_offloading_size=4.0` operates primarily as a hash-keyed prefix-cache retention tier rather than live preemption swap when `enable_prefix_caching=False`, producing minimal end-to-end gain on unique single-turn prompts (`fcfs_offload`: `180.2` vs `181.1` goodput, `7` vs `9` preempts).

## Consequences

- **Simulator fidelity improved sharply:** Across all 27 M6 runs, mean relative throughput error fell **`75.38% → 19.81%`**, E2E P50 MAE fell **`181.94s → 17.94s`**, and TTFT P95 MAE fell **`459.32s → 40.39s`**. Fitted KV-scan slopes for `0.6B` and `1.7B` matched within `7%` (`2.67` vs `2.88 ms/1kKV`), consistent with their identical `112 KiB/tok` KV geometry.
- **Cache telemetry is trustworthy:** Unseen W1 `fcfs_instrumented` and all 6 M10-A diverse-prompt runs (even with prefix caching ON) now report **`0.000`** prefix hits.
- **Model-scale and regime generalization improved without claiming universal dominance:** `headroom_adaptive_v2` recovered `+12.5 pp` SLO / `+37.8%` goodput over v1 on `Qwen3-1.7B` (W5), matched `nested_wait` on non-stationary `regime_shift` (`91.7%` SLO, highest goodput `235.2 tok/s`), and delivered **`6.8×` lower interactive TTFT median** (`21.06s → 3.08s`) and **`4.2×` lower reasoning TTFT median** (`18.28s → 4.34s`) on `Qwen3-4B` natural KV pressure (`512` blocks, no cap). Meanwhile, `nested_wait` still leads stationary constrained `0.6B`/`1.7B` workloads (`W1`, `W5`, `M10-A`) on SLO attainment and preemption count.
