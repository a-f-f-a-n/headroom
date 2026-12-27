# Can v4 start sooner while preserving the stream?

## Decision rule

The primary workload remains the 96-request parcel mix at six arrivals/s on a single T4, Qwen3-0.6B, 960 MiB KV. Require **both** mean run P95 below 300 ms and at least 99% of all offered requests meeting all original timing and completion checks. Report pooled P95, worst run and per-run passes too. One miss in 96 already fails 99% for that run. Use actual arrival times, preserve output limits, and count failures. Also report short versus document outcomes, streaming pace, maximum gaps and exact answer checks. A timing pass does not guarantee a correct answer.

The 17 transfer runs use source f530de3. They test a different workload, rate, cache size or model in every group. Keep each result separate. They cannot validate a new scheduler on the primary workload. A thinking limit changes the generation process, so compare that pair separately. All transfer results are exploratory, with one seed per setting.

## Offline screen

Reuse the eight pairs at seeds 801–808. Use 801–804 for cost fitting and development. Reserve 805–808 for comparisons after choosing candidates. The earlier aggregate analysis already covered all eight, so this is a retrospective check. Freeze v2 output lengths for each paired replay. The scheduler never receives the true lengths. Compare simulated baselines with the archived GPU measurements before interpreting candidate gains. Report sensitivity to slower steps. No simulator result can certify the hardware target.

Keep v4's decoder ordering. Compare an earlier prompt deadline, larger mixed batches, and larger batches gated by earned streaming time. Measure long gaps as well as average token pace. The current urgency signal uses up to 2,500 ms for a document, far beyond the desired 300 ms. Changing the scheduling objective must leave scoring untouched. Screen bounded short-request priority separately if head-of-line blocking persists.

## Candidate selection

On 801–804 we screened prompt caps 256, 512, 560, 608, 640, 704, 768, 896 and 1024. Compare v2 and frozen v4 against an earlier warning alone, a 640-token cap alone, the same cap with recovery, and a residual-aware variant. Use 640 for the comparison since the recovery version had the best mean P95 among caps with at least 99.9% development attainment. Include a bounded short-first variant. The recovery policy gives decoders a generation-only turn whenever the most delayed stream is more than 10 ms behind its cumulative pace. A request finishing during a slow mixed turn can still miss its target.

Exclude each trial's first measured active step from steady-state timing donors. The very first v4 step in seed 801 took 1,300 ms. Sampling that delay repeatedly in the middle of a warm trial would conflate two different effects. Preserve it in all hardware numbers and stress each variant separately with that delay once at the beginning. Compare nominal timing with +10% step duration and the older independent step calibration. Use five draws per seed and condition. Report draws as repeated simulations, never as independent hardware seeds.
