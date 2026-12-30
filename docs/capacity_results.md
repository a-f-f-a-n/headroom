# What does async scheduling buy on a T4?

**Stock async vLLM had the best first-token capacity. Async calibrated v4 kept more answers streaming on time under overload.** Choose the policy based on which delay matters. The data does not establish a general speedup.

The [protocol](capacity_protocol.md) compares three policies on the same NVIDIA T4 within each seed, using randomized order, one process per policy, vLLM 0.35.0, Transformers 5.25.1 and [pinned Qwen3 revisions](../configs/qwen3_revisions.json). Stock uses the native async FCFS scheduler without the Headroom subclass. The pilot pins FP16, 32 sequence slots, a 2,048-token step budget, prefix caching and equal KV capacity across each comparison. This tests one explicit stock configuration. It does not search every vLLM tuning option.

## Three seeds with the admission guard

At 6 requests/s, async v4 met **1,274/1,296 deadlines** versus **1,027/1,296** for stock. It led on all three seeds. The 100% attainment in the [original single-seed run](#longer-confirmation) did not hold across the rerun. First-token latency and end-to-end latency both favored stock.

This is a comparison of the current schedulers. The hard guard was enabled in both v4 variants. It blocked backfill on **0 of 54,874 scheduler steps**. The event counts record when the scheduler stopped admission to let running jobs drain. They do not measure every possible change in queue order. For a workload that triggered blocking, see the separate [Azure and BurstGPT comparison](host_validation.md#t4-admission-check).

### Results by rate

Each cell gives **on time / mean first-token P95 in ms**. Counts span three 72-second windows per rate and policy. Latencies average three within-window percentiles. Only stock at 4 requests/s passed the [capacity gates](capacity_protocol.md#finite-load-test), which check the worst seed for first-token latency.

| Requests/s | Offered per policy | Stock | Sync v4 | Async v4 |
|---:|---:|---:|---:|---:|
| 4 | 864 | **863 / 256** | 858 / 298 | 860 / 345 |
| 5 | 1,080 | 1,048 / 286 | 1,070 / 660 | 1,080 / 564 |
| 6 | 1,296 | 1,027 / 440 | 928 / 4,251 | 1,274 / 2,069 |

At 4 requests/s the worst sync v4 P95 was 323 ms, despite its 298 ms mean. At 5, stock met the latency gate but missed the 99% attainment requirement. At 6, async v4 missed both.

### Six requests per second by seed

| Seed | Order | Stock hits | Sync v4 hits | Async v4 hits | Stock / sync / async first-token P95 (ms) |
|---|---|---:|---:|---:|---|
| 1641 | Sync, async, stock | 348 | 302 | 427 | 478 / 4,033 / 1,841 |
| 1642 | Async, stock, sync | 315 | 328 | 415 | 457 / 5,075 / 2,436 |
| 1643 | Stock, sync, async | 364 | 298 | 432 | 383 / 3,646 / 1,931 |

Each policy received 432 requests per seed here. The original 1641 prompts and arrival times matched exactly. These are three matched seeds, including one previously inspected seed. We did not pool the historical trial with them.

| Async v4 minus stock | Mean change | Exact paired bootstrap 95% interval | Two-sided sign-flip p |
|---|---:|---:|---:|
| Timely requests/s | +1.081 | +0.935 to +1.210 | 0.25 |
| Deadline attainment | +19.06 percentage points | +15.74 to +23.15 | 0.25 |
| First token and first visible answer P95 | +1,630 ms | +1,363 to +1,978 | 0.25 |
| Per-token P95 | −50.7 ms | −56.1 to −44.6 | 0.25 |
| End-to-end P95 | +750 ms | +476 to +1,039 | 0.25 |

We enumerated all 27 ordered seed resamples and eight sign assignments. With three pairs, even unanimous signs give p = 0.25. The intervals describe variation in this small sample. They do not establish a general speedup. [All paired comparisons and guard counts](../experiments/guarded_sustained.json)

Across 9,720 completed requests there were zero execution failures, length stops or raw exact matches. Neither v4 variant recorded a preemption. Stock lacks that telemetry. Out of 3,240 matched outputs per pair, token sequences differed 16 times for stock versus async v4, 12 times for stock versus sync v4 and 14 times between v4 variants. [Per-window results](../experiments/guarded_sustained.csv) · [Summary](../experiments/guarded_sustained_summary.csv) · [Sequence comparisons](../experiments/guarded_sustained_sequences.csv)

### Guarded deadline sensitivity

Rescoring the same 6 requests/s responses at 2.5× the per-token deadline moved stock to **1,294** timely responses versus **1,274** for async v4. At the original deadlines async v4 led by 247. This changes scoring only. [All factors and seeds](../experiments/guarded_sustained_sensitivity.csv)

### Reproducing the guarded run

Run `python -m benchmarks.reports.guarded_sustained` from the checkout with Transformers 5.25.1 installed. For offline verification pass `--local /path/to/tokenizers` containing the pinned `0.6B` tokenizer. This reads the three downloaded archives, checks their digests, the shared commit, pinned runtime, input equality, service targets and guard telemetry, and decodes visible answer boundaries again. It leaves the original tables untouched.

The [plan](capacity_protocol.md#confirmation-with-the-admission-guard) called for one assignment. Colab ended two sessions during the first trial of the next seed. The verified checkpoints contained all three policies for [1641](../results/gpu_guarded_sustained/) and [1642](../results/gpu_guarded_resume/) respectively. Each interrupted trial restarted from scratch. The [last assignment](../results/gpu_guarded_final/) completed 1643. Each seed used one T4, with the same [source revision](https://github.com/a-f-f-a-n/headroom/commit/139a342) across assignments. Hardware variation and seed variation cannot be separated. Elapsed assignment time including interruptions cost an estimated 1.473 CU at 1.32 CU/hour, within the separate 2.5 CU ceiling.

## Original campaign before admission protection

The following studies retain their original measurements and scoring for comparison.

## Short load sweeps

Each cell covers three windows on different assignments, one per seed, with 48 parcel retrieval requests per policy per window. Each assignment swept rates in increasing order with nine seconds between arrival windows. All use Qwen3-0.6B with 960 MiB of KV memory. Each cell reports **on-time count out of 144 / mean first-token P95 in ms**. The [full summary](../experiments/capacity_summary.csv) also gives the worst P95 across seeds, which determines the latency pass.

| Offered req/s | Native async | Calibrated v4 | Async calibrated v4 |
|---:|---:|---:|---:|
| 1 | 144 / 228 | 144 / 232 | 143 / 273 |
| 2 | 144 / 225 | 144 / 230 | 144 / 225 |
| 4 | 144 / 251 | 144 / 312 | 144 / 326 |
| 5 | 138 / 302 | 143 / 669 | 144 / 545 |
| 6 | 130 / 298 | 138 / 968 | 144 / 668 |
| 8 | 65 / 947 | 129 / 2,599 | 138 / 2,057 |
| 10 | 28 / 856 | 121 / 2,682 | 140 / 2,138 |
| 12 | 34 / 1,184 | 120 / 2,715 | 136 / 2,190 |

**The strict gate** requires P95 first token under 300 ms on every seed, 99% pooled deadline attainment, stable latency, no spill, failures or truncations. The highest contiguous passing rates starting at 1 were 4 for stock and 2 for sync v4. Async v4 passed 2 in isolation but had no contiguous pass because seed 1601 reached 351 ms at 1. Zero in the machine-readable summary encodes this outcome. It does not mean the scheduler cannot serve requests. At 5, stock passed two seeds but missed six requests on the third.

**Why the trade-off arises.** Reading long inputs and advancing existing answers share a batch token budget. At 10 requests/s stock missed the token pace deadline 107 times, async v4 zero times. Mean per-token P95 fell from 104.85 to 43.88 ms, while first-token P95 more than doubled. Async v4's median first-token delay grew 1,487 ms within one window. The measured 6.90 timely responses/s versus 1.73 for stock includes drain time and cannot be interpreted as sustained capacity.

**How much evidence?** At 10 requests/s the paired async v4 minus stock difference was +5.177 timely requests/s (95% paired bootstrap interval +4.696 to +5.926, two-sided sign-flip p = 0.25). At 6 it was +0.447 (+0.007 to +1.197, p = 0.25). With three seeds there are only 27 ordered bootstrap resamples and eight sign assignments. Even unanimous signs cannot yield p below 0.25. The [complete contrasts](../experiments/capacity.json) enumerate both distributions for each pair, metric and rate. Treat the rates as exploratory, with no multiple-testing adjustment.

## Longer confirmation

An independent seed ran for 72 seconds at each rate on the same T4. Cells give **timely count / first-token P95 in ms**. Bold cells met all gates.

| Offered req/s | Requests per policy | Stock | Sync v4 | Async v4 |
|---:|---:|---:|---:|---:|
| 4 | 288 | **288 / 272** | **288 / 280** | 288 / 368 |
| 5 | 360 | 356 / 281 | 358 / 705 | 360 / 540 |
| 6 | 432 | 371 / 390 | 348 / 2,841 | 432 / 1,405 |

Stock passed at 4 in both studies. At 5 its 98.89% deadline attainment narrowly missed the 99% requirement. Synchronous v4 passed at 4 in the long window after missing the short sweep. At 6, async v4 delivered 6.00 timely requests/s versus 5.16 for stock and 4.79 for sync v4. Mean time per subsequent token at P95 was 44.8, 92.9 and 51.8 ms respectively. Correct and on-time counts at that rate were 388, 337 and 316. Async v4 missed the first-token target at all three rates. These windows support an operating estimate on this workload. They cannot establish a production maximum.

Across [3,240 requests](../experiments/sustained.csv) there were no failures, length stops, raw exact matches or recorded Headroom preemptions. Parsed accuracy was 957/1,080 for stock and sync v4, 955/1,080 for async v4. [Output sequences](../experiments/sustained_sequences.csv) differed four times between stock and sync, five between stock and async v4, and five between the two v4 variants. The longer test has one seed, so no across-seed confidence interval is reported.

### Per-token deadline sensitivity

Run `python -m benchmarks.analysis.tpot_sensitivity` from the checkout root to regenerate [all 36 scores](../experiments/tpot_sensitivity.csv) from the verified seed 1641 archive. The script multiplies each request’s TPOT deadline by 1, 1.2, 1.5 and 2.5. It preserves the original token streams, timestamps, completion checks and other deadlines. TPOT measures the average interval after the first token for each response.

At 6 requests/s stock missed the original per-token limit 61 times. One of those requests also missed the first-token target, so even at 2.5× it reached only 431/432. Synchronous v4 still missed 53 first-token deadlines. Async v4 met all original class deadlines but had a higher end-to-end P95 than stock (2.079 versus 1.934 seconds). A scheduler configured with different token budgets could make different decisions. This retrospective check measures sensitivity to scoring only.

## Transfer tests

These are individual probes using the same 0.6B cost table without refitting. Each cell counts timing passes. Model-size probes used a 2,048-token context and 768 MiB KV budget. Other probes used 960 MiB.

| Probe | Offered req/s | Stock | Sync v4 | Async v4 |
|---|---:|---:|---:|---:|
| Azure lengths | 2 | 1/24 | 1/24 | 1/24 |
| BurstGPT lengths | 2 | 4/24 | 4/24 | 4/24 |
| Mixed lookup and reasoning | 4 | 9/18 | 13/18 | 14/18 |
| Qwen3-1.7B parcels | 6 | 20/48 | 22/48 | 29/48 |
| Qwen3-4B parcels | 6 | 0/48 | 0/48 | 5/48 |

- [Public traces](../configs/transfer.md) preserve relative arrival spacing and token counts with synthetic input IDs. All 144 generations ended at their forced length. These are timing-only probes. Five Azure and three BurstGPT requests per policy had no visible answer boundary. First-answer percentiles exclude missing values. Async v4 recorded one preemption on Azure.
- Each mixed run had one truncated reasoning request with no visible answer. Stock, sync and async v4 scored 8/18 raw and 13/18 parsed, with 7, 9 and 10 correct on time respectively. Four token sequences differed in every pair.
- All larger-model runs finished without truncation. Each policy scored 32/48 raw and 37/48 parsed on 1.7B, and 40/48 both ways on 4B. No generated sequences changed between schedulers within either model. At 4B, even the best timing result missed 43/48. The offered rate was too high for these settings.

## Accounting and reproducibility

All 3,942 requests in the short sweeps and transfer trials ran without engine errors. The only natural length stops were the three mixed reasoning requests above. Headroom recorded no other preemptions. Stock lacks internal per-request preemption counters, represented by blank fields.

Timing passes use separate class budgets. In milliseconds, interactive limits are 600 first token, 600 first visible answer, 50 per subsequent token and 5,000 total. Long inputs use 2,500 / 2,500 / 60 / 22,000. Reasoning uses 1,500 / 18,000 / 60 / 28,000. First-token and first-answer latencies coincide on the parcel runs. Timing success alone cannot establish correctness.

The short sweeps had **zero strict six-digit matches**. The [client parser](slack_results.md#accuracy-after-parsing) recovered 1,036, 1,036 and 1,037 correct responses out of 1,152 per policy in stock, sync, async order. Correct and timely counts were 745, 976 and 1,020. Among 1,152 paired outputs, stock differed from sync v4 once and from async v4 twice. The v4 variants differed three times. See [request-level sequence comparison counts](../experiments/capacity_sequences.csv) and [all per-window measurements](../experiments/capacity.csv) including TTFT, TTFAT, TPOT, end-to-end P95, missing values and miss counts.

### Why seed 1601 was repeated

A [pilot](../results/gpu_capa) at commit `c1ca650` ran all three schedulers on 384 requests each. The async timing model carried earlier forecast errors forward even after GPU completions. Its peak estimated backlog reached 1,730 ms with at most one batch outstanding. [Rebasing the queue](../headroom/engine/inflight.py) on completion reduced that estimate to 215 ms on the repeat. This is a model estimate, not measured GPU latency. The entire comparison was repeated at `2894a04` and only the corrected cohort enters the tables. Seed 1601 had been inspected before the correction. Seeds 1602 and 1603 were fresh.

Rebuild the tables from the repository root after installing the project and Transformers 5.25.1. The report downloads pinned tokenizers only. Supply `--local /path/to/tokenizers` with subdirectories `0.6B`, `1.7B` and `4B` for offline runs.

```bash
python -m benchmarks.reports.capacity_report results/gpu_cap{r,b,c,d,e,f}
python -m benchmarks.reports.capacity_report --sustained results/gpu_caps
python -m scripts.build_dashboard Headroom.html
```

Each directory contains a usage ledger and SHA-256-verified archive. [Trial definitions](../benchmarks/campaign.py) and [verification](../benchmarks/reports/capacity_report.py) check matched prompts, revisions, GPU, runtime, client boundaries and policy coverage.

### GPU usage

The eight new assignments (including the diagnostic pilot) used an estimated 2.923 CU at 1.32 CU/hour by elapsed time. The [ledger](../experiments/colab_usage.csv) totals 5.402 CU including the earlier slack and ladder assignments against the 6 CU phase limit. Live balances moved from 191.61 to 189.28 CU over the eight assignments. Balance readings and elapsed estimates differ, so use the higher elapsed estimate for budgeting. Each run was downloaded, digest-checked and stopped. The final live check showed zero assignments.

### Where the slowest starts spent their time

In each 72-second window, take the slowest 5% of starts, rounding the count up. Every selected request was long-context for both v4 variants. The table shows **means for those same requests** in async v4, in milliseconds. Each row adds up before rounding. The means describe the tail and differ from the P95 threshold.

| Requests/s | Tail count | Arrival to engine enqueue | Enqueue to first scheduled batch | First schedule to token | Total |
|---:|---:|---:|---:|---:|---:|
| 4 | 15 | 40 | 4 | 356 | 400 |
| 5 | 18 | 41 | 137 | 423 | 602 |
| 6 | 22 | 39 | 1,185 | 381 | 1,605 |

At 6 requests/s queueing accounted for 74% of time to first token in this group. At 4 requests/s it accounted for 1%. The final interval includes prompt processing, gaps between chunks and delivery to the client. These timestamps cannot separate their individual costs. Stock lacks the scheduler events for this breakdown. The run predates the age guard.

Run `python -m benchmarks.analysis.ttft_tail` to regenerate [both v4 breakdowns](../experiments/ttft_tail.csv) from the verified sustained archive.
