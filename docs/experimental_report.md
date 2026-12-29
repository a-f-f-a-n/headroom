# Headroom Experimental Report

> Historical M1–M12 material. See [measurement corrections](validation.md) before interpreting SLOs or answer timing.

This report summarizes measured real-GPU (`vLLM 0.35.0` on Google Colab Tesla T4) and CPU discrete-event simulator findings for Milestones M0–M7. All metrics below are taken directly from raw artifacts under `results/gpu_m5/`, `results/gpu_m6/`, and `results/sim/`. Real-GPU and simulated results are strictly separated.

---

## 1. Experimental Setup & Fairness Controls

- **Hardware:** Google Colab `Tesla T4` (`15360 MiB`, compute capability `7.5`, driver `580.82.07`, measured burn rate `1.32 CU/hr`). (`L4` returned HTTP 503 on allocation attempts.)
- **Inference engine:** `vLLM 0.35.0`, `PyTorch 2.14.0+cu130`, `Python 3.13.18`, `async_scheduling=False`, `dtype="auto"`, `enforce_eager=False`, `temperature=0.0`.
- **Models:** `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` (both verified `</think>` token ID `151668`, `<think>` token ID `151667`).
- **Warmup:** 4 concurrent warmup requests (~32, 128, 384, 512 words, `max_tokens=32`) before starting `nvidia-smi` sampling or timers.
- **Constrained KV budget:** `kv_cache_memory_bytes=460_000_000` yielded **`62` physical blocks × `64` tokens/block = `3,968` tokens** on `Qwen3-0.6B` (`~7.17 MiB/block`, peak GPU VRAM `1,989 MiB` vs `11.7 GiB` unconstrained) and the same memory ceiling for `Qwen3-1.7B`.
- **Workload classes & SLO targets (E2E / TPOT / TTFT):**
  - `interactive`: `5.0s` E2E, `50 ms` TPOT, `0.6s` TTFT (`enable_thinking=False`, `max_tokens=96`).
  - `reasoning`: `28.0s` E2E, `60 ms` TPOT, `1.5s` TTFT, `18.0s` TTFAT (`enable_thinking=True`, `max_tokens=768`).
  - `long_context`: `22.0s` E2E, `60 ms` TPOT, `2.5s` TTFT (`enable_thinking=False`, `max_tokens=256`).
  - `shared_prefix`: `7.0s` E2E, `50 ms` TPOT, `1.0s` TTFT (`enable_thinking=False`, 4 repeated ~360-word prefixes).
- **Output-length equivalence audit (`scripts/diagnose_trace.py`):** **7/7 workload/seed groups passed** (`max_out_len_diff` between `0.00%` and `3.78%`), confirming no scheduler improved latency/goodput by shortening outputs:
  - `memory_constrained_Qwen3-0.6B_s42`: `3.15%`, `s43`: `1.94%`
  - `bursty_Qwen3-0.6B_s42`: `0.54%`, `s43`: `3.78%`
  - `shared_prefix_Qwen3-0.6B_s42`: `0.00%`, `low_load_Qwen3-0.6B_s42`: `0.00%`, `memory_constrained_Qwen3-1.7B_s42`: `0.00%`.

---

## 2. Isolated Calibration & Sim-vs-Real Fidelity

### 2.1 Single-Request Calibration (`REAL GPU`, M5-A & M5-B)

12 sequential requests (`enable_prefix_caching=False`, `ignore_eos=True`) spanning `[64, 192, 384, 768, 1280]` approximate prompt tokens and `[32, 64, 128, 256]` output tokens:

| Model | Samples Used | Prefill Slope | Decode Slope | TTFT MAE | E2E MAE | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen3-0.6B` | 12 | `0.2544 ms/tok` | `10.53 ms/tok` | `0.0230 s` | `0.1280 s` | Clean linear fit (down from `3.89 ms/tok` pre-warmup in `exp-003`) |
| `Qwen/Qwen3-1.7B` | 11 | `0.3595 ms/tok` | `19.97 ms/tok` | `0.0292 s` | `0.1731 s` | `cal-0000` (`1.17s` cold spike) dropped by `drop_first_if_outlier=True` (MAE fell `0.197s → 0.029s`) |

Configs saved at [`configs/sim_t4_qwen3_0_6b_calibrated.json`](../configs/sim_t4_qwen3_0_6b_calibrated.json) and [`configs/sim_t4_qwen3_1_7b_calibrated.json`](../configs/sim_t4_qwen3_1_7b_calibrated.json).

### 2.2 27-Run Replay Fidelity (`SIMULATED vs REAL GPU`)

Replaying the exact real-GPU arrivals, prompt lengths, and output lengths from all 27 M6 runs through `DiscreteEventSimulator` ([`results/gpu_m6/sim_vs_real_fidelity.json`](../results/gpu_m6/sim_vs_real_fidelity.json)):

- **Mean relative throughput error:** `75.4%` (`real ~266–297 tok/s` vs `simulated ~61–73 tok/s` on W1).
- **Mean absolute E2E P50 error:** `181.94 s`; **Mean absolute TTFT P95 error:** `459.32 s`.
- **Root cause:** `SimulatorConfig.estimate_step_time_s()` multiplies the batch=1 decode slope (`10.53 ms/tok`) linearly by `num_decode_tokens`. On a real GPU, decode is **memory-bandwidth-bound on model weight reads**, so batching `N` sequences amortizes weight reads sub-linearly instead of scaling by `N`.
- **What the simulator still gets right:** Directional preemption behavior. On W1, both real GPU and simulator agree that `fcfs` suffers far more preemptions than headroom-buffered policies (real: `fcfs 19/20 → nested_wait 14/14 → headroom_adaptive 11/12`; sim: `fcfs 134/177 → nested_wait 14/21 → headroom_adaptive 22/35`).

Chart: [`results/charts/observability/sim_vs_real_fidelity.png`](../results/charts/observability/sim_vs_real_fidelity.png)

---

## 3. Real-GPU Multi-Policy Results (`REAL GPU`, M6, 27/27 Runs, 736/736 Completed)

### 3.1 Aggregate Summary (mean ± std across seeds where `n=2`)

| Workload / Model | Policy | n | SLO% | TTFT P50 | TTFT P95 | TTFAT P95 | Goodput (tok/s) | Throughput (tok/s) | Fairness | Preemptions | Recomp. Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W1** `mc` / `0.6B` | `vllm_default_fcfs` | 1 | `84.4%` | `4.59s` | `17.36s` | `20.91s` | `270.7` | `279.3` | `0.772` | *untracked* | *untracked* |
| **W1** `mc` / `0.6B` | `fcfs_instrumented` | 2 | `70.3±7.8%` | `5.53±0.73s` | `19.91±0.37s` | `24.64±3.88s` | `219.8±15.7` | `281.6±15.1` | `0.865±0.085` | `19.5±0.5` | `7,589±419` |
| **W1** `mc` / `0.6B` | `pascal_phase` | 2 | `57.8±4.7%` | **`0.10±0.04s`** | `25.88±2.59s` | `25.88±2.59s` | `205.5±19.8` | `287.5±2.4` | `0.752±0.039` | `17.0±1.0` | `12,923±648` |
| **W1** `mc` / `0.6B` | `nested_wait` | 2 | **`73.4±1.6%`** | `1.50±0.26s` | `24.87±3.49s` | `25.42±2.94s` | **`245.9±6.9`** | `288.7±1.9` | **`0.934±0.044`** | `14.0±0.0` | `8,930±460` |
| **W1** `mc` / `0.6B` | `headroom_adaptive` | 2 | `67.2±10.9%` | `1.96±0.31s` | `25.30±3.51s` | `25.30±3.51s` | `224.4±31.2` | **`288.7±1.0`** | `0.888±0.049` | **`11.5±0.5`** | `8,696±1,362` |
| **W2** `bursty` / `0.6B` | `fcfs_instrumented` | 2 | `96.9±3.1%` | `0.04±0.00s` | `0.64±0.59s` | `5.67±5.61s` | **`351.8±10.8`** | **`354.5±13.4`** | `0.998±0.002` | `15.0±13.0` | `2,654±1,716` |
| **W2** `bursty` / `0.6B` | `pascal_phase` | 2 | **`98.4±1.6%`** | `0.04±0.00s` | **`0.06±0.01s`** | **`2.33±2.26s`** | `338.0±4.0` | `348.2±6.3` | `0.999±0.001` | `9.0±7.0` | `6,279±4,786` |
| **W2** `bursty` / `0.6B` | `nested_wait` | 2 | **`98.4±1.6%`** | `0.04±0.00s` | `2.59±2.53s` | `6.05±2.30s` | `342.8±8.7` | `344.1±10.0` | `0.999±0.001` | `9.5±7.5` | **`2,381±1,342`** |
| **W2** `bursty` / `0.6B` | `headroom_adaptive` | 2 | `96.9±3.1%` | `0.04±0.00s` | `5.87±5.79s` | `7.01±4.65s` | `337.6±5.0` | `339.3±6.7` | `0.998±0.002` | **`4.0±3.0`** | `2,887±2,099` |
| **W3** `prefix` / `0.6B` | `fcfs_instrumented` | 1 | `100.0%` | `0.05s` | `0.09s` | `0.09s` | `122.1` | `122.1` | `1.000` | `0` | `0` |
| **W3** `prefix` / `0.6B` | `headroom_adaptive` | 1 | `100.0%` | `0.05s` | `0.10s` | `0.10s` | `122.1` | `122.1` | `1.000` | `0` | `0` |
| **W4** `low_load` / `0.6B` | `vllm_default_fcfs` | 1 | `100.0%` | `0.04s` | `0.06s` | `0.48s` | `235.7` | `235.7` | `1.000` | `0` | `0` |
| **W4** `low_load` / `0.6B` | `fcfs_instrumented` | 1 | `100.0%` | `0.04s` | `0.05s` | `0.48s` | `237.2` | `237.2` | `1.000` | `0` | `0` |
| **W4** `low_load` / `0.6B` | `nested_wait` | 1 | `100.0%` | `0.04s` | `0.06s` | `0.48s` | `235.2` | `235.2` | `1.000` | `0` | `0` |
| **W4** `low_load` / `0.6B` | `headroom_adaptive` | 1 | `100.0%` | `0.04s` | `0.06s` | `0.50s` | `236.4` | `236.4` | `1.000` | `0` | `0` |
| **W5** `mc` / `1.7B` | `vllm_default_fcfs` | 1 | `41.7%` | `15.78s` | `21.93s` | `40.85s` | `58.6` | `158.3` | `0.860` | *untracked* | *untracked* |
| **W5** `mc` / `1.7B` | `fcfs_instrumented` | 1 | `45.8%` | `14.02s` | **`20.97s`** | `39.94s` | `63.2` | `160.1` | `0.811` | `15` | `7,630` |
| **W5** `mc` / `1.7B` | `nested_wait` | 1 | **`54.2%`** | **`0.75s`** | `39.06s` | **`39.06s`** | **`96.2`** | `179.3` | `0.830` | **`7`** | **`4,273`** |
| **W5** `mc` / `1.7B` | `headroom_adaptive` | 1 | `33.3%` | `3.13s` | `38.91s` | `40.28s` | `45.8` | **`180.5`** | **`0.896`** | `12` | `8,385` |

*Note:* W1 and W5 recorded real prefix cache hit ratios of `89–92%` (shared document template words in synthetic long-context prompts); W3 recorded `90.8%` prefix cache hits. In W1 s42, `7/11` reasoning requests completed `</think>` within 768 tokens; in W2 s42 `3/16`; in W5 s42 `4/10`.

### 3.2 Per-Class Trade-Off Breakdown (`REAL GPU`, from `diagnostics.json`)

- **W1 s42 (`Qwen3-0.6B`, `n=6` interactive, `15` long_context, `11` reasoning):**
  - `fcfs_instrumented` starves short requests: `interactive` SLO **`16.7%`** (`TTFT p95=18.86s`), `long_context` `93.3%`, `reasoning` `90.9%` (`TTFAT p95=24.04s`).
  - `pascal_phase` protects `interactive` (`100%`, `TTFT p95=0.27s`) and `reasoning` (`100%`, **`TTFAT p95=11.83s`**, −50.8% vs FCFS) but crushes `long_context` (**`20.0%` SLO**, `12,275` recomputed tokens).
  - `headroom_adaptive` balances W1 s42 best: `interactive` **`100%`** (`2.47s`), `reasoning` **`100%`** (`17.12s`), `long_context` `53.3%` (`11` total preemptions, −42% vs FCFS).
  - `nested_wait` holds the most consistent multi-seed balance: `interactive` `66.7%/80.0%`, `reasoning` `90.9%/100.0%`, `long_context` `66.7%/38.5%`.
- **W5 s42 (`Qwen3-1.7B`, `n=4` interactive, `10` long_context, `10` reasoning):**
  - `fcfs_instrumented`: `interactive` **`25.0%`** (`TTFT p95=20.71s`), `long_context` `70.0%`, `reasoning` `30.0%` (`TTFAT p95=46.54s`).
  - `nested_wait`: `interactive` **`100.0%`** (`TTFT p95=1.69s`, `0` preemptions), `reasoning` **`60.0%`** (`TTFAT p95=30.59s`), `long_context` `30.0%` (`+52.2%` overall goodput, `−53.3%` preemptions, `−44.0%` recomputed tokens).
  - `headroom_adaptive`: `interactive` `50.0%`, `long_context` `40.0%`, `reasoning` `20.0%` (highest fairness `0.896` and throughput `180.5 tok/s`, lowest SLO `33.3%`).

Charts:
- [`gpu_kv_and_preemptions_timeline.png`](../results/charts/observability/gpu_kv_and_preemptions_timeline.png)
- [`gpu_policy_comparison.png`](../results/charts/observability/gpu_policy_comparison.png)
- [`gpu_class_latency_breakdown.png`](../results/charts/observability/gpu_class_latency_breakdown.png)
- [`gpu_low_load_check.png`](../results/charts/observability/gpu_low_load_check.png)
- [`gpu_goodput_vs_fairness.png`](../results/charts/observability/gpu_goodput_vs_fairness.png)

---

## 4. Simulator Sweeps & Ablations (`SIMULATED`)

1. **Constrained-KV 132-run sweep (`results/sim/summary.json`, `400` blocks, `24` max seqs, 2 seeds):**
   - Under recompute-based preemption without admission reserves, aggressive priority/phase policies enter a **recomputation death spiral**: `cascade_budget` `16.7%` SLO (`770.9%` recompute), `skip_join_mlfq` `35.0%` (`1609.1%`), `pascal_phase` `35.8%` (`1275.0%`), `fcfs` `58.3%` (`316.5%`), vs `srpt_oracle *` `89.2%`, `headroom_adaptive` `97.5%` (`64.0%`), and `nested_wait` `100.0%` (`35.6%`).
2. **Initial ablation (`results/sim/ablation_memory_constrained.json`):** Removing `enable_memory_reserve` dropped `headroom_adaptive` from `96.7% → 66.7%` SLO (`39 → 270` preemptions); removing `enable_smart_victim` jumped preemptions `39 → 223`.
3. **3-seed calibrated ablation (`results/sim/calibrated_ablations.json`, `0.35 rps` unsaturated regime):** On `memory_constrained`, removing `enable_memory_reserve` jumped preemptions **`0.3 → 4.3`** and TTFT P95 **`3.67s → 5.27s`**; removing `enable_latency_budget` raised TTFT P95 to `4.82s`; removing `enable_aging` dropped TTFT P95 to `2.41s` (explicit fairness-vs-tail trade-off).

Chart: [`results/charts/observability/calibrated_ablations.png`](../results/charts/observability/calibrated_ablations.png)

---

## 5. Negative Results, Bugs Caught, & Where Headroom Loses

1. **`headroom_adaptive` lost to `nested_wait` on W1 s43 and W5 (`Qwen3-1.7B`):**
   - On `Qwen3-1.7B`, `headroom_adaptive` dropped to `33.3%` SLO / `45.8` goodput vs `nested_wait`'s `54.2%` SLO / `96.2` goodput.
   - Cause: `HeadroomVLLMConfig` used a fixed `est_decode_tok_s=100.0` prior (appropriate for `0.6B`, ~2× optimistic for `1.7B`'s `~50 tok/s`), and its `max_reserve_frac=0.20` + `starvation_threshold_s=6.0` tier promoted large stalled `long_context` requests ahead of salvageable short/reasoning work.
   - Lesson: Under real model-scale shifts, **simple KV-headroom admission + smaller-prompt ordering + productive victim choice (`nested_wait`) generalizes more robustly** than uncalibrated multi-signal scoring.
2. **M5-D `lng-0008` 4x-thrashing pathology (caught & fixed):**
   - In M5-D, all-or-nothing waiting parking plus a linear victim penalty evicted one 935-token `long_context` prompt **4 consecutive times** (`1,095` tokens recomputed; `headroom_adaptive` had `9` preemptions vs `7` on FCFS). Switching to per-request admission (`can_admit_request`) plus exponential repeat-preemption protection (`2.5 ** preempts`) cut W1 preemptions from `19.5 → 11.5`.
3. **Cold-start JIT & `</think>` stripping bugs (caught & fixed):**
   - Single-prompt warmup in `exp-003` left Triton unified-attention JIT compilation inside the timed window (`TTFT p95=1.35s`, skewed `3.89 ms/tok` prefill fit). Fixed with 4-shape warmup + `drop_first_if_outlier=True` in calibration.
   - vLLM strips special tokens from `out.text` under default `skip_special_tokens=True`, causing `"</think>" in out.text` to report `0` reasoning tokens in `exp-003`. Fixed by inspecting `out.token_ids` for token ID `151668`.
4. **W1 `vllm_default_fcfs` vs `fcfs_instrumented` instrumentation gap:** On W1 s42, `vllm_default_fcfs` achieved `84.4%` SLO vs `78.1%` for `fcfs_instrumented` (while on W5 `fcfs_instrumented` was `45.8%` vs `41.7%`). Flushing JSONL traces inside `EngineCore` introduces minor jitter on tight runs; comparing all experimental policies against `fcfs_instrumented` controls for this overhead.
5. **W3 & W4 (neutral regimes):** Under unconstrained low load (`W4`, `0.7 rps`) or zero-preemption shared-prefix load (`W3`, `90.8%` cache hit rate), all policies perform identically (`235.2–237.2 tok/s` and `122.1 tok/s`, respectively), confirming the `< 50%` occupancy zero-reserve bypass avoids gratuitous overhead.

---

## 6. Compute Budget Ledger

| Session | GPU | Duration | Measured CU | Balance After |
| --- | --- | ---: | ---: | ---: |
| `exp-001` | L4 | ~195s retry (HTTP 503) | `0.00` | `199.76` |
| `exp-002` | Tesla T4 | ~25s | `0.00` | `199.76` |
| `exp-003` | Tesla T4 | ~310s | `0.03` | `199.73` |
| `exp-004` (M5) | Tesla T4 | ~750s (~12.5m) | `0.20` | `199.53` |
| `exp-005` (M6, 27 runs) | Tesla T4 | ~2,600s (~43m) | `0.97` | `198.56` |
| `exp-006` (M9, sweeps + 4 runs) | Tesla T4 | ~990s (~16.5m) | `0.32` | `198.24` |
| `exp-007` (M10, 14 runs + PCIe/prefill) | Tesla T4 (L4=503) | ~2,260s (~37.7m) | `0.84` | `197.40` |
| **Total (M1–M12)** | | | **`2.36 CU`** | **`197.40 CU`** |

Active Colab sessions at completion: `0`. Over `157 CU` above the `>= 40.0 CU` reserve floor.

---

## 7. Follow-On Investigations (M9–M11)

> **Engine version note:** Fresh Colab installs during M9–M10 resolved `vLLM 0.36.0` (vs `0.35.0` in M5–M6). Comparisons below keep hardware (`Tesla T4`, `dtype="half"`), seeds, prompt traces, and KV budgets controlled, and verify output-length equivalence across policies within each workload.

> **Retroactive M6 telemetry disclosure (`cached_tokens` bug):** The `~89–92%` prefix-cache hit ratios noted for M6 W1/W5 in Section 3.1 were inflated by a telemetry bug in `HeadroomVLLMScheduler.schedule()`, which called `get_num_cached_tokens(req)` *after* `super().schedule()` had already allocated blocks for newly admitted prompts. Fixing it in M9 (reading `NewRequestData.num_computed_tokens` / `get_computed_blocks` pre-allocation and returning `0` when prefix caching is disabled) yielded `0.000` on unseen W1 `fcfs_instrumented` and `0.000` across all 6 diverse M10-A runs. W3 (`shared_prefix`) genuinely benefited from prefix reuse.

### 7.1 Roofline Batch-Amortized Simulator Fidelity (M9, `REAL GPU` Sweep + 27-Run Replay)

Pure-decode concurrent sweeps across `B ∈ {1, 2, 4, 8, 16, 32}` × `L ∈ {128, 512, 1024}` (`18` points per model, `results/gpu_m9/roofline_bench_*.json`):

- **`Qwen/Qwen3-0.6B`:** `B=1, L=128` took `8.10 ms` (`123.5 tok/s`) vs `B=32, L=128` at `23.45 ms` (`1,364.4 tok/s`, **11.0× throughput for 2.9× latency**). At `L=1024`, throughput saturated flat between `B=16` (`315.1 tok/s`) and `B=32` (`314.6 tok/s`) — direct evidence of KV-scan bandwidth saturation. Fitted roofline parameters: `weight_read=6.868 ms`, `decode_marg=0.1647 ms/tok`, `attn=2.6677 ms/1kKV` (**step MAE `0.524 ms`, `2.41%` rel error**).
- **`Qwen/Qwen3-1.7B`:** `B=1, L=128` took `17.31 ms` (`57.8 tok/s`) vs `B=32, L=128` at `38.00 ms` (`842.2 tok/s`, **14.6× throughput for 2.2× latency**). Fitted roofline parameters: `weight_read=16.404 ms`, `decode_marg=0.2849 ms/tok`, `attn=2.8768 ms/1kKV` (**step MAE `0.821 ms`, `2.27%` rel error**).
- **Physics consistency check:** `0.6B` and `1.7B` share identical KV geometry (`28` layers, `8` KV heads, `head_dim=128` = `112 KiB/tok`), and their fitted KV-scan slopes match within `7%` (`2.67` vs `2.88 ms/1kKV`), while `weight_read` scales `2.39×` with model parameters.

Replaying all 27 M6 runs through `DiscreteEventSimulator` (`results/gpu_m9/sim_vs_real_fidelity_roofline.json`):

| Step Model | Mean Rel. Throughput Error | E2E P50 MAE | TTFT P95 MAE |
| --- | ---: | ---: | ---: |
| Linear (M6, batch=1 slope) | `75.38%` | `181.94 s` | `459.32 s` |
| **Roofline (M9, 18-pt sweep)** | **`19.81%`** | **`17.94 s`** | **`40.39 s`** |

Chart: [`results/charts/extended/roofline_fidelity_before_after.png`](../results/charts/extended/roofline_fidelity_before_after.png)

### 7.2 Online Self-Calibrating `headroom_adaptive_v2` vs. v1 & `nested_wait` (`REAL GPU`, M9)

| Workload / Seed | Policy | SLO% | Goodput (tok/s) | Preemptions | Fairness | Cache Hit | Output Diff vs M6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| W1 `0.6B` s42 | `fcfs_instrumented` (fixed-cache) | `78.1%` | `238.3` | `23` | `0.780` | **`0.000`** | `3/32` (`11,322` vs `11,155`) |
| W1 `0.6B` s42 | `headroom_adaptive` (v1, M6) | `78.1%` | `255.6` | `11` | `0.936` | *buggy 0.887* | — |
| W1 `0.6B` s42 | `headroom_adaptive_v2` (M9) | `68.8%` | `250.9` | **`10`** | `0.898` | **`0.000`** | `2/32` (`11,219` vs `11,085`) |
| W1 `0.6B` s43 | `headroom_adaptive` (v1, M6) | `56.3%` | `193.2` | **`12`** | `0.839` | *buggy 0.895* | — |
| W1 `0.6B` s43 | `headroom_adaptive_v2` (M9) | `62.5%` | `203.7` | `14` | **`0.921`** | **`0.000`** | `6/32` (`13,386` vs `13,663`) |
| W5 `1.7B` s42 | `fcfs_instrumented` (M6) | `45.8%` | `63.2` | `15` | `0.811` | *buggy 0.900* | — |
| W5 `1.7B` s42 | `nested_wait` (M6) | **`54.2%`** | **`96.2`** | **`7`** | `0.830` | *buggy 0.900* | — |
| W5 `1.7B` s42 | `headroom_adaptive` (v1, M6) | `33.3%` | `45.8` | `12` | `0.896` | *buggy 0.900* | — |
| W5 `1.7B` s42 | `headroom_adaptive_v2` (M9) | `45.8%` | `63.1` | `10` | **`0.908`** | **`0.000`** | **`0/24`** (exact `10,495`) |

Fixing hardcoded speed priors, flat aging, and reserve sizing recovered **`+12.5 pp` SLO and `+37.8%` goodput** on `Qwen3-1.7B` over v1 (plus `+6.25 pp` SLO and `+0.082` fairness on W1 s43), **though `nested_wait` still leads stationary W1 and W5** on SLO and goodput — confirming that simpler admission-reserve policies stay hard to beat on stationary workloads.

Chart: [`results/charts/extended/headroom_v2_vs_nested_wait_gpu.png`](../results/charts/extended/headroom_v2_vs_nested_wait_gpu.png)

### 7.3 Diverse Zero-Cache-Hit Prompts & Offload vs. Recompute Crossover (`REAL GPU`, M10-A & M10-B)

**M10-A (`Qwen3-0.6B`, 32-domain non-overlapping corpus, `28` reqs, `1.8 rps`, `460 MB` KV, `0–3/28` output diffs):**

| Prefix Cache | Policy | SLO% | Goodput (tok/s) | Throughput | Preemptions | Recomp. Tokens | Fairness | Cache Hit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OFF | `fcfs_instrumented` | `75.0%` | `181.1` | `206.9` | `9` | `7,279` | `0.867` | `0.000` |
| OFF | `nested_wait` | **`85.7%`** | **`188.0`** | **`212.0`** | **`5`** | **`5,689`** | **`0.986`** | `0.000` |
| OFF | `pascal_phase` | `78.6%` | `167.3` | `199.7` | `8` | `10,390` | `0.966` | `0.000` |
| OFF | `headroom_adaptive_v2` | `82.1%` | `179.2` | `207.5` | `7` | `7,141` | `0.977` | `0.000` |
| ON | `fcfs_instrumented` | `75.0%` | `183.0` | `209.2` | `9` | `9,345` | `0.867` | **`0.000`** |
| ON | `headroom_adaptive_v2` | `71.4%` | `162.1` | `208.0` | `9` | `9,164` | `0.935` | **`0.000`** |

**M10-B PCIe D2H+H2D vs. Prefill Recompute (Tesla T4, `~13.1 GB/s` D2H, `~12.3 GB/s` H2D):**

| Context `L` | `112 KiB/tok` RT (MiB) | `144 KiB/tok` RT (MiB) | `0.6B` Prefill (speedup) | `1.7B` Prefill (speedup) |
| ---: | ---: | ---: | ---: | ---: |
| `128` | `2.34 ms` (`14 MiB`) | `3.09 ms` (`18 MiB`) | `30.53 ms` (**`13.1×`**) | `33.72 ms` (**`14.4×`**) |
| `256` | `4.63 ms` (`28 MiB`) | `6.08 ms` (`36 MiB`) | `31.57 ms` (**`6.8×`**) | `53.39 ms` (**`11.5×`**) |
| `512` | `9.24 ms` (`56 MiB`) | `11.94 ms` (`72 MiB`) | `73.88 ms` (**`8.0×`**) | `112.56 ms` (**`12.2×`**) |
| `1024` | `18.39 ms` (`112 MiB`) | `23.77 ms` (`144 MiB`) | `213.60 ms` (**`11.6×`**) | `292.35 ms` (**`15.9×`**) |
| `2048` | `36.86 ms` (`224 MiB`) | `47.50 ms` (`288 MiB`) | `739.16 ms` (**`20.1×`**) | `870.57 ms` (**`23.6×`**) |
| `4096` | `74.04 ms` (`448 MiB`) | `94.28 ms` (`576 MiB`) | `2,802.04 ms` (**`37.8×`**) | `3,122.02 ms` (**`42.2×`**) |

Because prefill attention scales quadratically while PCIe transfer scales linearly, offload beats full prefill recompute at **every** tested length (`L=128..4096`). However, enabling `vLLM 0.36.0`'s native `kv_offloading_size=4.0, kv_offloading_backend="native"` on M10-A (`enable_prefix_caching=False`) ran cleanly with little end-to-end difference (`fcfs_offload`: `75.0%` SLO / `180.2` goodput / `7` preempts; `pascal_phase_offload`: `78.6%` / `171.8` / `8` preempts) because `OffloadingConnector` operates primarily as a hash-keyed prefix-cache tier rather than swapping live preempted in-progress decode sequences.

Chart: [`results/charts/extended/diverse_zero_cache_and_offload.png`](../results/charts/extended/diverse_zero_cache_and_offload.png)

### 7.4 Non-Stationary Regime Shift (`REAL GPU` M10-C & `SIMULATED` M11)

**M10-C (`REAL GPU`, `Qwen3-0.6B`, 36 prompts, `460 MB` KV, `1–3/36` output diffs):**

| Policy | Overall SLO% | Goodput (tok/s) | Preemptions | Fairness | P1 (Int. Burst) | P2 (Rea.+Long) | P3 (Mixed Tail) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fcfs_instrumented` | `69.4%` | `211.9` | `19` | `0.951` | `12/12 (100%)` | `12/12 (100%)` | **`1/12 (8%)`** |
| `nested_wait` | **`91.7%`** | `233.5` | **`7`** | **`0.961`** | `12/12 (100%)` | `10/12 (83%)` | **`11/12 (92%)`** |
| `headroom_adaptive_v2` | **`91.7%`** | **`235.2`** | `10` | **`0.961`** | `12/12 (100%)` | `11/12 (92%)` | `10/12 (83%)` |

**M11 (`SIMULATED`, 5 seeds, constrained `62`-block roofline model):** On `0.6B`, `headroom_adaptive_v2` achieved **`87.3%` SLO** (Phase 3 **`84.0%`**) vs `nested_wait` `82.0%` (`67.0%`) and `fcfs` `78.7%` (`49.0%`); on `1.7B`, `headroom_adaptive_v2` achieved **`72.0%` SLO** (Phase 3 **`57.0%`**) vs `nested_wait` `67.3%` (`36.0%`) and `fcfs` `53.3%` (`4.0%`), while `nested_wait` retained higher token goodput (`81.6` vs `73.1 tok/s`, `3.4` vs `9.8` preemptions).

Chart: [`results/charts/extended/regime_shift_timeline.png`](../results/charts/extended/regime_shift_timeline.png)

### 7.5 `Qwen/Qwen3-4B` Natural Memory Pressure (`REAL GPU`, M10-D, No Artificial Cap)

Running `Qwen/Qwen3-4B` (`dtype="half"`, `gpu_memory_utilization=0.88`, `max_model_len=4096`, `enforce_eager=False`, **no `kv_cache_memory_bytes` cap**) allocated **`512` natural KV blocks (`32,768` tokens)** on Tesla T4. All 3 runs reached `peak_kv=1.0` with **bit-for-bit identical output lengths (`0/20` diffs, `7,776` tokens)**. *(Note: all 3 scored `0.0%` against the `0.6B/1.7B` E2E SLO thresholds because `4B` runs slower; class TTFT medians and throughput reveal the scheduling separation.)*

| Policy | Throughput (tok/s) | Interactive TTFT Med (`n=2`) | Reasoning TTFT Med (`n=5`) | Long-Context TTFT Med (`n=13`) | Preemptions | Recomp. Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fcfs_instrumented` | `67.5` | `21.06 s` | `18.28 s` | `15.46 s` | `2` | `2,386` |
| `nested_wait` | `67.2` | `21.34 s` | `18.55 s` | `15.60 s` | **`1`** | `2,767` |
| **`headroom_adaptive_v2`** | **`68.1`** | **`3.08 s` (`6.8×`)** | **`4.34 s` (`4.2×`)** | **`14.13 s`** | **`1`** | **`2,052`** |

Chart: [`results/charts/extended/qwen3_4b_natural_pressure.png`](../results/charts/extended/qwen3_4b_natural_pressure.png)

### 7.6 Value of Output-Length Prediction (M11, Deduplicated Real Traces + `SIMULATED` Noise Sweep)

- **Real-trace Ridge regression (`308` deduplicated prompts across M5–M10, 5-fold CV, zero leakage):** MAE **`30.65` tokens**, median AE **`26.26` tokens**, $R^2_{\log}=0.9288$, Spearman $\rho=0.9112$, mean inference latency **`0.73 µs`/prompt**.
- **Noise sweep inside `headroom_adaptive_v2` (constrained `62`-block roofline `0.6B`, 5 seeds):** Even a perfect oracle predictor (`σ=0.00`) moved `memory_constrained` goodput only from `62.7 → 65.0 tok/s` (`+3.7%`), and `σ ∈ [0.0, 2.0]` stayed flat within `62.2–68.7 tok/s`. On `heterogeneous`, `headroom_adaptive_v2` with class EWMA achieved `96.7%` SLO (`0.996` fairness) vs `96.3%` at `σ=0.00` and `98.0%` for `srpt_oracle` (`oracle=True`).
- **Takeaway:** `headroom_adaptive_v2`'s class-EWMA + SLO-proportional aging + prompt-size tie-breaker is already robust to output-length noise. Exact length knowledge yields major gains mainly when driving aggressive SRPT preemption directly (`srpt_oracle` hit `50.3%` SLO on `memory_constrained` via `156.4` preemptions vs `v2` `42.6` and `nested_wait` `15.2`).

Chart: [`results/charts/extended/length_prediction_noise_curve.png`](../results/charts/extended/length_prediction_noise_curve.png)

---

## 8. Reproduction Commands

```bash
# CPU tests, lint, simulation sweep, and ablations
PYTHONPATH=. pytest -v
ruff check headroom benchmarks tests scripts
PYTHONPATH=. python3 benchmarks/simulation/run_sim.py --sim-config configs/sim_constrained_kv.json --output-dir results/sim --num-requests 60 --arrival-rate 5.0 --seeds 42 43
PYTHONPATH=. python3 benchmarks/simulation/run_calibrated_ablations.py --sim-config configs/sim_t4_qwen3_0_6b_calibrated.json --out results/sim/calibrated_ablations.json --seeds 42 43 44 --arrival-rate 0.35

# Roofline fitting, fidelity replay, M11 studies, and charts
PYTHONPATH=. python3 scripts/fit_roofline_configs.py
PYTHONPATH=. python3 benchmarks/analysis/replay_sim_fidelity.py --matrix-dir results/gpu_m6 --sim-cfg-06b configs/sim_t4_qwen3_0_6b_roofline.json --sim-cfg-17b configs/sim_t4_qwen3_1_7b_roofline.json --out results/gpu_m9/sim_vs_real_fidelity_roofline.json
PYTHONPATH=. python3 benchmarks/simulation/run_extended_sim_studies.py
PYTHONPATH=. python3 benchmarks/plots/plot_extended.py
```
