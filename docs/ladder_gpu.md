# T4 validation of the v4 variants and async v2

**Table-based v4 delivered the most timely responses, 474/480.** That is two more than frozen v4. Its average first-token P95 fell by 195 ms, but remained 635 ms above the 300 ms target. No run met both latency and 99% attainment. Keep the experimental policies opt-in.

## Five matched seeds

Each seed from 1501 through 1505 used a randomized order of seven policies, 96 identical parcel prompts per policy at six arrivals/s and a 960 MiB KV allocation. All seven trials within each seed shared one T4 assignment. Each ran in its own process. The [campaign](../benchmarks/campaign.py) pinned vLLM 0.35.0, Transformers 5.25.1 and the [Qwen3-0.6B revision](../configs/qwen3_revisions.json). The GPU snapshot was commit `e2b8288`. This exploratory hardware test included variants that lost the [CPU comparison](v4_ladder.md).

Latency columns are means of run-level P95s in milliseconds. TTFT and time to first answer were identical for these non-thinking responses. TPOT is the per-request average time per subsequent output token. Timely throughput counts responses meeting all deadlines regardless of answer content.

| Policy | Timely /480 | TTFT and TTFAT | TPOT | E2E | Timely/s | Parsed correct | Parsed and timely |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 | 379 | 324 | 81.73 | 1,621 | 4.659 | 430 | 339 |
| Async v2 | 431 | 326 | 68.85 | 1,409 | 5.308 | 430 | 386 |
| Guarded v4 | 472 | 1,129 | 52.48 | 1,897 | 5.672 | 429 | 421 |
| Table v4 | 474 | 935 | 53.09 | 1,689 | 5.719 | 429 | 423 |
| Online v4 | 470 | 1,026 | 54.72 | 1,780 | 5.682 | 430 | 420 |
| One-page v4 | 437 | 1,386 | 53.78 | 2,161 | 5.193 | 430 | 389 |
| Hybrid v4 | 469 | 950 | 54.13 | 1,740 | 5.690 | 429 | 418 |

All 3,360 main requests completed with zero failures, truncations and preemptions. There were zero strict exact matches. The last two columns use the [previously frozen parser](slack_results.md#accuracy-after-parsing). Relative to frozen v4, table and hybrid changed zero generated token sequences. The two v2 modes, online and one-page each differed from frozen v4 on one request.

The one-page rule had 24 first-token misses on seed 1505. That run was first on a fresh assignment, had 3,103 ms first-token P95 and delivered only 64/96 timely responses. We retained it. Assignment and startup effects could contribute. Across all five seeds this policy also had 19 TPOT misses. All other main policies missed only TPOT deadlines. No main request missed the end-to-end deadline.

## Paired uncertainty

The [full analysis](../experiments/ladder_gpu.json) contains seed differences, every within-group contrast, changed sequence counts and interrupted observations. We enumerated all 3,125 ordered seed bootstrap samples using their count-vector multiplicities and all 32 sign assignments for two-sided tests. With five pairs the smallest possible two-sided sign-flip p-value is 0.0625. Percentile intervals and sign-flip tests are distinct procedures. These exploratory results cannot establish a statistically significant win at 5%.

| Difference | Mean | Exact bootstrap 95% interval | Sign-flip p |
|---|---:|---:|---:|
| Table minus guarded, TTFT P95 ms | −194.56 | [−355.97, −40.02] | 0.125 |
| Table minus guarded, TPOT P95 ms | +0.61 | [+0.10, +1.54] | 0.0625 |
| Table minus guarded, attainment points | +0.42 | [0.00, +0.83] | 0.50 |
| Table minus guarded, timely/s | +0.048 | [−0.002, +0.112] | 0.1875 |
| Async minus sync v2, TTFT P95 ms | +2.44 | [−19.05, +18.57] | 1.00 |
| Async minus sync v2, TPOT P95 ms | −12.89 | [−20.95, −7.17] | 0.0625 |
| Async minus sync v2, attainment points | +10.83 | [+5.00, +19.38] | 0.0625 |
| Async minus sync v2, timely/s | +0.649 | [+0.304, +1.157] | 0.0625 |

Async v2 gained 26, 5, 4, 11 and 6 timely answers per seed with identical output sequences to synchronous v2. Its strongest gain was faster output after the first token. V4 remains synchronous because its controller treats the interval between dispatches as completed GPU work. A future async v4 would need to track outstanding work explicitly.

## Controls and probe

On the single complete FCFS group, seed 1501, stock FCFS fell from 64 to 52 timely responses with async enabled. Instrumented FCFS rose from 71 to 88. Both pairs had zero token differences and all four had zero failures and truncations. Stock preemptions were unobserved. Instrumented preemptions were zero. Single-seed contrasts are descriptive only. Do not generalize the v2 async effect to every engine configuration.

All 208 mixed-step measurements matched their requested shapes across two shuffled repetitions of 104 cases. The table reduced P95 underestimation from 36.82 to 24.07 ms while increasing mean absolute error from 20.88 to 23.08 ms. For prompts over 256 tokens, it overestimated by 30.28 ms on average. The measurements capture scheduler-to-scheduler intervals including dispatch cost. The [raw archive](../results/gpu_ladder/artifacts.zip) includes the warm-up trace and per-shape results.

## Checkpoints, cost and reproduction

Colab ended the first assignment after the first full seed, the probe and two verified controls. The interrupted controls delivered 53/96 for instrumented sync and 69/96 for stock async. We retained both in the JSON and repeated all four controls on the next assignment. The third control had started but no verified result survived. The second assignment also covered seed 1502, the third 1503–1504 and the last 1505. Each completed download was SHA-256 checked and verified against the plan. After the interruption we requested shutdown only after final verification on each replacement T4.

The [elapsed-time estimate](../experiments/colab_usage.csv) was 1.596 CU across four assignments. Live balance went from 192.98 to 191.61 CU, a reported 1.37 CU decrease. Billing can lag. Final usage was 0.00 CU/hour with zero active assignments. No larger GPU was used.

Rebuild the [per-run CSV](../experiments/ladder_gpu.csv) and paired JSON with the pinned Transformers version and tokenizer. This command only reads archived runs. Omit the local option to fetch the pinned tokenizer.

```sh
python -m benchmarks.ladder_report --local /path/to/tokenizers \
    results/gpu_ladder results/gpu_ladderb results/gpu_ladderc results/gpu_ladderd
```
