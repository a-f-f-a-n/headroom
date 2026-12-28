# When should v4 slow down prompt processing?

## Why the CPU prediction reversed

The old simulator reserved a token for each active answer before trimming prompt work. On the T4, v3 lowered a **shared** budget. A long prompt already in the running queue could spend the entire allowance before an answer got its next token. All 96 output sequences matched in the original pair. Neither policy preempted a request. The [instrumented reruns](regression_results.md) found 8,223 skipped decode opportunities for v3 and zero for v2. Putting decodes first restored service even with the cap.

The [new replay](../benchmarks/native_audit.py) varies batch construction while holding the timing model fixed. It uses five timing draws per archived run from independent parcel seeds 801–804, with the same arrivals, lengths and SLOs as each archived run. Those measured dispatch-to-dispatch intervals include scheduling time. This control differs from the much earlier synthetic CPU study that favored v3. With the newer timings even the legacy model gives v2 a small average lead, but reverses seeds 711 and 714.

| Parcel seed | T4 passes, v2 / v3 | Legacy prediction | Native prediction |
|---|---:|---:|---:|
| 510 original | 89 / 13 | 89 / 85.4 | 89 / 39.4 |
| 510 rerun | 78 / 20 | 89 / 85.4 | 89 / 39.4 |
| 711 | 77 / 31 | 84.4 / 88.8 | 84.4 / 50.6 |
| 712 | 78 / 27 | 87.6 / 86.0 | 87.6 / 54.0 |
| 713 | 61 / 41 | 88.0 / 84.0 | 88.0 / 41.2 |
| 714 | 83 / 26 | 88.2 / 89.0 | 88.2 / 71.0 |

**The new replay gets the ordering right in all five rerun pairs, up from three.** It still overestimates v3 by 26.4 passes on the original workload. V2 stays optimistic too. V3 averages 920 skipped opportunities per rerun in simulation against 1,645 on hardware. The ordering result alone cannot establish timing accuracy.

| Replayed runs | Mean absolute error in passes /96, legacy → native | Mean absolute error in timely requests/s |
|---|---:|---:|
| Original pair | 36.40 → 13.40 | 2.263 → 0.845 |
| Five rerun pairs | 34.84 → 17.26 | 2.163 → 1.107 |
| Full 25-run factorial including those pairs | 30.52 → 16.13 | 1.906 → 1.043 |
| Five sequence-limit runs | 37.32 → 15.32 | 2.525 → 1.097 |

Errors average absolute differences across policies, runs and draws. Replay throughput uses first arrival to last completion. The GPU campaign uses its recorded makespan. All [320 replay rows](../experiments/native_replay.csv) are retained.

### What the simulator reproduces

Set `SimulatorConfig(batch_construction="vllm_exact")` with a supported policy such as `make_policy("adaptive_v3")`. The [planner](../headroom/simulator/native.py) follows the [vLLM 0.35.0 running and waiting passes](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L815), applies Headroom's queue ordering and counts both partial prefills and decode grants against one limit. Analytic timing charges the configured step cost once. Set `native_overhead_s` for additional wrapper cost only when excluded from the timing model. Recorded wrapper time divided by measured steps was approximately 0.069 ms for v2 and 0.152 ms for v3. Adding it again to the empirical intervals would double count it.

Scope is synchronous single-stage dense text. The CPU still approximates kernel times, KV accounting and preemption. It cannot reproduce asynchronous execution or the GPU allocator exactly. Prefix groups use a block-weighted LRU bounded by `prefix_cache_blocks` (default capacity equals the KV block count). Actual hits refresh recency and queue probes do not. Groups evict as units from a separate reuse model. Active KV and reusable prefixes do not share a physical allocator. For historical reproduction select `batch_construction="legacy"` and `legacy_unbounded_prefix=True`.

## CPU selection

The [protocol](slack_protocol.md) froze the split before selection. The opt-in `guarded_v4_slack` keeps decode-first service. For every active stream, compute accrued credit as grants times target interval minus time elapsed. Subtract the projected cost of a full mixed step from credit plus one more target interval. A negative minimum triggers throttling. All streams must recover at least 15 ms of projected slack to release the cap. With no active decoder the full budget is available. While tight, the chosen setting allows 560 prompt tokens, dropping to zero if the worst credit falls below −25 ms.

We swept seven caps and three debt thresholds against frozen v4 on eight development streams. Two points survived the [frontier and eligibility checks](../experiments/slack_development_summary.csv). The 560/25 setting won on first-token latency. We tested only that choice against frozen v4 on twelve new streams. Each stream resamples archived v2 lengths with fresh jitter, 96 arrivals at six per second. Templates and timing donors remain shared.

| Held-out CPU | Mean TTFT P95 | Mean TPOT P95 | Timely/s | All deadlines |
|---|---:|---:|---:|---:|
| Frozen v4 | 690.0 ms | 48.75 ms | 5.882 | 1,147/1,152 |
| Slack-gated v4 | 251.9 ms | 43.09 ms | 5.917 | 1,147/1,152 |

All twelve pairs improved first-token P95. No requests failed. The three mean objectives all improved, qualifying the candidate for T4 validation. No rejection or survival predictor was active.

## Accuracy after parsing

[Client rules](../benchmarks/client_scores.py) use only visible text after the recorded reasoning boundary, with special tokens and surrounding whitespace removed. A completion must stop normally and finish any thinking. All offered requests remain in the denominator. Strict match requires the exact gold string. The parser accepts six ASCII digits or a full sentence of the form “The tag of parcel 5 is **012345**.” The parcel ID must match the question, bold markers are optional and the final period is required. Reasoning responses may instead end with a single LaTeX boxed six-digit answer. Another distinct standalone six-digit string invalidates it. Comma-separated intermediate calculations are outside this check. These rules are task-specific. Wrong accepted answers count as errors. Parsing never consults the key until scoring.

| Historical sample | Offered | Incomplete | Strict correct | Accepted | Parsed correct | Parsed and timely |
|---|---:|---:|---:|---:|---:|---:|
| Original parcel pair | 192 | 0 | 0 | 192 | 172 | 92 |
| Earlier guarded parcels | 1,536 | 0 | 0 | 1,530 | 1,415 | 1,366 |
| Reasoning 920, rule development | 18 | 0 | 8 | 18 | 16 | 16 |
| Reasoning 511–515 | 60 | 8 | 9 | 51 | 47 | 30 |
| Reasoning 925 | 12 | 0 | 1 | 11 | 9 | 9 |

The original parcel parser came from prior inspection of guarded runs. The new T4 triplets provide fresh validation. [Historical scores by run and class](../experiments/client_scores.csv) include other transfer workloads. Format compliance and factual accuracy remain separate measures.

## Early rejection on overloaded Azure windows

This independent simulator intervention uses frozen v4 and the analytic T4 roofline. Only unstarted requests with elapsed time plus minimum prefill time strictly above their end-to-end deadline are rejected. The lower bound assumes possible prefix reuse, zero contention and no decode work. It applies only to the configured cost model. Set `reject_unrecoverable=True` to opt in. Rejections count as failures.

| Requests per second | Offered | Rejected | Timely off → on | Mean timely/s off → on |
|---|---:|---:|---:|---:|
| 1 | 1,200 | 93 | 277 → 299 | 0.175 → 0.207 |
| 2 | 1,200 | 316 | 107 → 110 | 0.069 → 0.114 |
| 4 | 1,200 | 525 | 48 → 47 | 0.031 → 0.072 |

Across [60 pairs](../experiments/azure_rejection.csv) spanning ten windows and two KV sizes, average goodput rose 42.4% from 0.09186 to 0.13082/s. Average run duration fell from 79.4 to 52.9 s. Only 24 more requests met their deadlines, and at the highest load one fewer did. Of 3,600 offers, 934 were rejected and zero otherwise failed. Long prompts (at least 1,024 tokens) lost 641/1,674 to rejection (38.3%) versus 293/1,926 (15.2%) for shorter prompts. Timely counts changed from 55 to 62 and 377 to 394 respectively. These are workload disparities, with no user demographics available. This trade-off favors keeping rejection off.

## Remaining-length prediction

The [Kaplan–Meier estimator](../headroom/schedulers/survival.py) tabulates the conditional mean remaining length by workload class. For generated count g, sum survival probabilities from g through the last follow-up minus one and divide by survival at g. This estimates a restricted mean because data beyond the last follow-up cannot identify an unrestricted tail. Event counts precede tied censors. Missing classes use the pooled table and active requests past support get one token before policy floors. Lookup takes constant time.

Eight held-out model/workload cells cover 284 deduplicated requests. We excluded the entire test workload mode from training. Older records lack explicit finish reasons, so 189 cap hits were treated as right-censored. Errors compare with observed capped lengths, which bias the evaluation of latent lengths. At 512 tokens only 88 requests remain.

| Estimator | MAE at arrival | MAE after 512 tokens | Timely /2,400 | Mean timely/s |
|---|---:|---:|---:|---:|
| Existing v2 | — | — | 1,655 | 0.91883 |
| Class mean | 54.10 | 18.53 | 1,667 | 0.92113 |
| Ridge | 55.97 | 60.41 | 1,667 | 0.92145 |
| Survival | 75.89 | 14.05 | 1,666 | 0.92074 |

[Late prediction improved](../experiments/survival_accuracy.csv), while [scheduling goodput](../experiments/survival_scheduling.csv) fell slightly versus Ridge. The scheduler intervention used 60 paired legacy v2 simulations across three synthetic mixes, ten seeds and two KV sizes. No requests failed. Keep survival optional.

## Reproduce from the repository root

Use the development dependencies for CPU work. Archive grading also requires the pinned Transformers version and matching tokenizer files. Omit the optional local path to fetch the pinned revisions.

```sh
python -m benchmarks.native_audit
python -m benchmarks.slack_screen
python -m benchmarks.slack_screen --check
python -m benchmarks.azure_rejection
python -m benchmarks.survival_study
python -m benchmarks.client_scores --local /path/to/tokenizers
python -m benchmarks.slack_report --local /path/to/tokenizers
ruff check headroom benchmarks tests scripts
pytest
```

The local tokenizer directory contains model-size subdirectories such as `0.6B`. These commands analyze downloaded data without allocating GPUs. The [T4 runner](../scripts/slack_t4.py) is a separate, billable action.
