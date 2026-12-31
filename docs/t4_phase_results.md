# Can v4 start faster on a T4?

Direct phase timing cut mean first-token P95 from **807 to 512 ms** while matching original async v4 at **285/288** deadlines. Adding deadline awareness reached **287/288** at **547 ms**. No configuration met the joint 300 ms and 99% target. These short comparisons do not replace the [longer T4 runs](capacity_results.md).

## Matched results

Each row covers the same 288 parcel requests. Latency columns average the three seed P95s in milliseconds. The first visible answer and first token coincided. Goodput averages the per-seed count meeting all deadlines divided by wall time including drain. The final column compares generated token sequences with original async v4.

| Async scheduler | On time | Timely correct | First token | Per token | End to end | Timely req/s | Changed sequences |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock vLLM | 261 | 233 | 285 | 58.5 | 1,243 | 5.404 | 1 |
| Original v4 | 285 | 249 | 807 | 42.9 | 1,403 | 5.761 | 0 |
| Mixed-step profile | 285 | 249 | 667 | 47.6 | 1,352 | 5.818 | 1 |
| Direct phase timing | 285 | 249 | 512 | 47.5 | 1,190 | 5.828 | 1 |
| Direct + completion feedback | 286 | 250 | 578 | 46.4 | 1,236 | 5.824 | 1 |
| Direct + deadline awareness | 287 | 251 | 547 | 47.3 | 1,233 | 5.862 | 1 |
| Direct + discrete chunks | 286 | 250 | 624 | 45.7 | 1,296 | 5.813 | 1 |
| All changes | 287 | 251 | 710 | 45.0 | 1,326 | 5.796 | 0 |

Each policy scored 252/288 with the validated parser and zero bare six-digit matches. Across all 2,304 requests there were zero failures and zero length stops. Instrumented v4 runs recorded zero preemptions. Stock preemptions were unavailable. Stock missed 10 interactive and 17 long-context deadlines. All v4 misses were interactive.

The direct estimator reduced first-token P95 on every seed. Its paired mean change was −295 ms (95% seed bootstrap interval −401 to −94 ms, two-sided sign-flip p = 0.25). The deadline variant reduced it by 260 ms (interval −359 to −83 ms, p = 0.25). Deadline count changes for that variant were −1, 0 and +3 per seed (p = 1). Three seeds give only eight sign patterns, so even three same-direction changes cannot establish significance at 5%. The comparisons are exploratory and unadjusted for multiple testing.

## What changed

The [L4 investigation](l4_calibration.md) found that a mixed-step fit mispriced pure decoding. We used the independent [T4 probe](../results/gpu_ladder/artifacts.zip) to rebuild a mixed-step profile, then added the following opt-in changes within v4.

- **Direct timing** uses separate prompt-only and decode-only measurements. It selects decoder count and KV occupancy as a proxy for aggregate context. Mixed work keeps the monotone mixed curve. Single-prompt measurements interpolate inside the measured range and fall back to the mixed curve outside it. Multiple prompts in a batch are priced by total tokens.
- **Feedback** compares issue and completion timestamps, subtracting time behind the previous finished batch. After eight observations it uses a rolling median of up to 32 ratios per phase, limited to 0.75–1.5 times the prior. These are host callback estimates and include host timing noise. Mean absolute decode completion forecast error fell from 8.71 to 6.88 ms versus direct timing. Mixed error rose from 22.96 to 24.29 ms.
- **Deadline awareness** allows up to three earned token intervals instead of two when a prompt has at most 150 ms left. The tightest active decoder still limits admission of prompt work. Only two measured completions had the urgency flag in the deadline arm and none in the combined arm. There is insufficient evidence to attribute their performance to urgency.
- **Discrete chunks** choose the highest predicted token throughput among powers of two from 32 to 2,048 that fit. Smaller budgets and complete prompt tails remain available. This extra rounding slowed starts in this test.

The experimental features remain opt-in. Direct timing is the simplest follow-up for a longer matched test. The combined configuration and the deadline arm tied on deadline count, while the combined version added 163 ms to mean first-token P95. No L4 or A100 scheduling improvement is claimed.

## Offline prediction check

Hold out each device/model probe in turn. Compare each observed synchronous gap to the median prediction from the other two probes. Errors below are mean absolute milliseconds for eligible steps, including host work. This tests repeated synthetic shapes on one device per type. It does not measure asynchronous service time.

| Device | Qwen3 | Decode, mixed fit → direct | Prefill, mixed fit → direct |
|---|---|---:|---:|
| L4 | 0.6B | 4.033 → 0.378 | 9.302 → 4.876 |
| L4 | 4B | 3.767 → 0.563 | 15.325 → 9.197 |
| A100 | 0.6B | 1.544 → 0.101 | 1.373 → 1.202 |
| A100 | 4B | 7.271 → 0.153 | 5.380 → 2.299 |

## Reproduction

Commit `d56b8ac` fixed the plan before GPU execution. Qwen3-0.6B FP16, 960 MiB KV, vLLM 0.35.0 and Transformers 5.25.1 were held constant. Each seed offers 96 held-out parcel requests at 6 requests/s in randomized scheduler order. Each trial starts a fresh process. The [first assignment](../results/gpu_phase_t4/usage.json) ended after two verified groups (1801, 1802) as the third began. We reran the entire third group (1803) on a [second T4](../results/gpu_phase_t4_resume/usage.json). No comparisons split a seed across GPUs.

Run the following from the repository root with benchmark dependencies and the pinned tokenizer. These commands require no GPU. The last command accepts `--local PATH` for a directory with a local `0.6B` tokenizer.

```sh
python -m benchmarks.analysis.phase_validation
python -m benchmarks.phase_profile
python -m benchmarks.reports.phase_t4 results/gpu_phase_t4 results/gpu_phase_t4_resume
```

[Trials](../experiments/phase_t4.csv) · [Exact paired resamples and sign flips](../experiments/phase_t4.json) · [Sequence differences](../experiments/phase_t4_sequences.csv) · [Completion forecasts](../experiments/phase_t4_timing.csv)

For a fresh GPU pilot, use `benchmarks.pilot` with `--policy guarded_v4_table --async-scheduling --phase-variant direct`. Other choices are `profile`, `feedback`, `deadline`, `tiles` and `full`. The bundled table is for T4 and 0.6B only. Add `--calibrate` for a new independent probe on other supported configurations. Omitting the phase flag preserves the original controller.
