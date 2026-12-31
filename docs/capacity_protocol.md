# Capacity and transfer protocol

The first pilot used `c1ca650`. An audit on seed 1601 exposed cumulative timing drift after early GPU completions. Rebase pending work on actual completions and repeat the entire matrix on one corrected snapshot. Report the pilot separately and treat 1601 as previously inspected. Compare the unmodified vLLM async FCFS scheduler, synchronous calibrated v4 and async calibrated v4. Use the same requests, generation caps, arrivals, precision, context and cache within each comparison, randomizing policy order by seed. Native async is the baseline for both latency and throughput. Keep async v4 opt-in even if a small test is favorable.

## Finite load test

For each of seeds 1601–1603, run 48 requests per rate at 1, 2, 4, 5, 6, 8, 10 and 12 requests/s. The parcel templates are shared but contents vary. Allow nine seconds after each arrival window. Count requests by offered time and include drain time in throughput. Test both whether a phase overlapped its predecessor and whether median first-token delay grew by more than 300 ms from the first half to the second.

Estimate the highest sustainable tested rate as the highest **contiguous** rate starting at 1 for which all conditions hold.

- Every seed has first-token P95 below 300 ms, no spill into this window, and at most 300 ms median latency growth.
- At least 99% of offered requests across seeds pass all class deadlines, with no failed or truncated requests.

Report per-seed results even when aggregate checks fail. This short test bounds the observed operating range for a specific traffic mix. It cannot establish steady-state capacity, a production guarantee or a precise saturation point.

## Transfer cases

Use the first 24 [Azure and BurstGPT rows](../configs/transfer.md) separately. Scale arrival spans to 2 requests/s while preserving within-window spacing. Use seeded synthetic token IDs of the original prompt lengths and force the recorded output lengths. Classify prompts at least 1,024 tokens as long. Report timing passes separately from natural completions. No text quality claim is possible.

Test mixed lookups and arithmetic with natural stopping, and parcel retrieval with Qwen3-1.7B and 4B using the same table fitted on 0.6B without refitting. These are single-seed probes. Record misses, token differences, raw and parsed accuracy, failures and length stops. Do not pool across hardware assignments within a workload or across model sizes.

## Longer confirmation

After seeing the first stock sweep on seed 1601, choose 4, 5 and 6 requests/s for an independent follow-up with seed 1641. Use 72 seconds of continuous arrivals per rate (288, 360 and 432 requests), nine seconds between windows, and randomized order of the three policies. Score each window with the same pass criteria. Keep these results separate even when they disagree with the three-seed test. A single longer run measures persistence over roughly a minute, with no estimate of variation between seeds.

## Confirmation with the admission guard

Repeat the original 72-second windows with seeds 1641, 1642 and 1643 in one T4 assignment. Preserve the original shuffled policy order on 1641. Rotate it on the two new seeds to balance position. The native async scheduler is unchanged. Require the hard guard in the manifest and initialization trace of both v4 variants. Count the steps where waiting for an aged request blocked backfill. This comparison evaluates the current system against stock. It cannot isolate the causal effect of the guard.

The primary comparison is async v4 versus stock at 6 requests/s. Report total counts, means of the three per-window latency percentiles, every seed, token differences and paired uncertainty. Repeat the TPOT sensitivity analysis. Apply the original capacity gates separately at each rate. Keep the original results separate, including the repeated seed.

## A100 transfer protocol

One Colab A100-SXM4 40 GB completed 18 trials and 7,776 requests. The notebook allocated the GPU and the CLI ran the benchmark on that same assignment. The [ledger](../results/gpu_a100_web/usage.json) records a conservative 1 CU allowance for prior usage and startup. It is a budget input, not a measured charge.

| Model | Async scheduler | On time across all rates | Highest consecutive passing rate | First-token P95 at 64 req/s | TPOT P95 at 64 req/s |
|---|---|---:|---:|---:|---:|
| 0.6B | Stock | 1,296/1,296 | 64 req/s | 86 ms | 15.4 ms |
| 0.6B | v4 with T4 timings | 1,296/1,296 | 16 req/s | 1,096 ms | 17.2 ms |
| 0.6B | v4 with A100 timings | 1,296/1,296 | 64 req/s | 107 ms | 13.8 ms |
| 4B | Stock | 1,212/1,296 | 32 req/s | 309 ms | 76.9 ms |
| 4B | v4 with T4 timings | 1,296/1,296 | 16 req/s | 1,327 ms | 22.1 ms |
| 4B | v4 with A100 timings | 1,296/1,296 | 32 req/s | 401 ms | 36.5 ms |

P95 values average three seed percentiles. The 300 ms first-token gate applies to **each seed**. At 48 req/s, A100-calibrated v4 on 4B averaged 287 ms but one seed reached 423 ms. Stock met only 129/144 deadlines there and 75/144 at 64 req/s. All 84 misses exceeded the per-token limit. Both v4 variants recovered those deadlines. Recalibration restored parity with stock on the short-window capacity test. Three seeds on one GPU provide limited evidence about repeatability.

There were zero failures and zero length stops. A100-calibrated v4 and stock differed in two generated sequences per model. They tied on parsed correctness at 1,147/1,296 for 0.6B and 1,121/1,296 for 4B. On 4B, 1,121 parsed answers arrived on time with recalibration versus 1,045 with stock.

Rebuild from the [verified archive](../results/gpu_a100_web/artifacts.zip) with `python -m benchmarks.reports.a100 results/gpu_a100_web` using the pinned tokenizers. See [per-window metrics](../experiments/a100.csv), [paired estimates](../experiments/a100.json) and [output differences](../experiments/a100_sequences.csv).

### Test design

- Use the pinned Qwen3-0.6B and 4B models in FP16 with 960 and 4,096 MiB of KV memory respectively. Compare within a model. All three policies use async scheduling.
- Compare native stock, calibrated v4 with the original T4 timing table, and the same v4 with a fresh device profile. Keep the hard admission guard on for both v4 variants.
- For the fresh profile, run an independent synchronous [mixed-step probe](../benchmarks/mixed_probe.py) before starting the measured process. Fit a monotone piecewise-linear curve per observed decoder count using median matched timings, pooling cache occupancies. Extrapolate from the last two knots beyond the probe range. The zero-prompt estimate is extrapolated too. These estimates may differ from asynchronous service time. Keep unmatched probes in the archive.
- Use seeds 1701, 1703 and 1705 for 0.6B and 1702, 1704 and 1706 for 4B. Rotate scheduler order. Each trial offers 48 parcel requests at each of 4, 6, 8, 12, 16, 24, 32, 48 and 64 requests/s with nine-second gaps. Apply the short-window gates above and flag spillover. A pass at 64 only sets a lower bound on the tested range.
- Require whole matched triplets on one assignment per seed. Include drain time, failures, length stops, output differences and paired seed uncertainty. The [report](../benchmarks/reports/a100.py) requires all six triplets. This sweep cannot establish sustained throughput.

The runner `scripts.slack_t4` requests A100 hardware only for `--campaign a100`. Select complete groups such as `--groups cap1701 cap1702`. Pass cumulative CU already used for this experiment via `--spent` and a fresh output directory. The separate campaign ceiling is 17.75 CU including setup and retries, with at least 40 CU reserved. Verify live usage before each allocation and after cleanup.

## L4 transfer results

The same 18 trials ran on one NVIDIA L4 across 7,776 requests. **Device calibration helped 0.6B but hurt 4B.** Both v4 variants use the same admission guard. Only the timing table changes. Latencies below average three per-seed P95s at the highest offered rate. Deadline counts cover all nine rates.

| Model | Async scheduler | On time | Timely and parsed correct | Passed through | First-token P95 at 64 req/s | TPOT P95 at 64 req/s |
|---|---|---:|---:|---:|---:|---:|
| 0.6B | Stock | 1,296/1,296 | 1,149 | 48 req/s | 295 ms | 18.9 ms |
| 0.6B | v4 with T4 timings | 1,296/1,296 | 1,149 | 16 req/s | 1,179 ms | 18.2 ms |
| 0.6B | v4 with L4 timings | 1,296/1,296 | 1,149 | 48 req/s | 345 ms | 18.6 ms |
| 4B | Stock | 288/1,296 | 244 | None | 3,178 ms | 334.5 ms |
| 4B | v4 with T4 timings | 848/1,296 | 742 | None | 5,533 ms | 41.6 ms |
| 4B | v4 with L4 timings | 744/1,296 | 650 | None | 6,635 ms | 37.5 ms |

For 0.6B, stock averaged 295 ms at 64 requests/s but one seed reached 314 ms. Every seed must stay below 300 ms. For 4B, no policy passed even at 4 requests/s. At that rate stock met 126/144 deadlines, while both v4 variants met 144/144 but exceeded the first-token target.

Across the 4B sweep, stock missed the per-token limit 966 times. Both v4 variants eliminated those misses. All 448 deadline misses with T4 timings and all 552 with L4 timings involved late first tokens. L4 calibration lost on every 4B seed despite identical v4 output sequences. The synchronous timing probe may overestimate the cost of mixing prompts into asynchronous batches. See the [trace analysis and probe validation](l4_calibration.md) for the measured delay and remaining uncertainty. These short windows establish no sustained rate.

No requests failed or hit the length limit. Compared with stock, L4-calibrated v4 changed zero output sequences on 0.6B and one on 4B. All three policies produced 1,121 parsed correct answers on 4B.

### Reproduction

Colab initially returned HTTP 503 for L4 and G4 allocations. A browser-created L4 assignment succeeded and the CLI ran the benchmark on that assignment. The [ledger](../results/gpu_l4_web/usage.json) uses 10.6 CU as a conservative prior budget allowance. The balance fell from 178.20 to 175.16 CU at shutdown and then to 174.93 CU on recheck (3.27 CU total decrease). G4 remains untested. The 17.75 CU allowance covers all devices and retries.

Use `--campaign l4` or `--campaign g4` for a new allocation. The workload identifier `a100` denotes the shared arrival schedule. The campaign and recorded GPU identify the hardware. Rebuild from the [verified archive](../results/gpu_l4_web/artifacts.zip) using `python -m benchmarks.reports.a100 --device l4 results/gpu_l4_web` with the pinned tokenizers. See [window metrics](../experiments/l4.csv), [paired estimates](../experiments/l4.json) and [sequence differences](../experiments/l4_sequences.csv).
