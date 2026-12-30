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
