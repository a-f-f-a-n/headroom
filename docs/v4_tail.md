# Can v4 start sooner while preserving the stream?

## Decision rule

The primary workload remains the 96-request parcel mix at six arrivals/s on a single T4, Qwen3-0.6B, 960 MiB KV. Require **both** mean run P95 below 300 ms and at least 99% of all offered requests meeting all original timing and completion checks. Report pooled P95, worst run and per-run passes too. One miss in 96 already fails 99% for that run. Use actual arrival times, preserve output limits, and count failures. Also report short versus document outcomes, streaming pace, maximum gaps and exact answer checks. A timing pass does not guarantee a correct answer.

The 17 transfer runs use the f530de3 base archive with [documented launch and reporting corrections](v4_transfer.md). They test a different workload, rate, cache size or model in every group. Keep each result separate. They cannot validate a new scheduler on the primary workload. A thinking limit changes the generation process, so compare that pair separately. All transfer results are exploratory, with one seed per setting.

## Offline screen

Reuse the eight pairs at seeds 801–808. Use 801–804 for cost fitting and development. Reserve 805–808 for comparisons after choosing candidates. The earlier aggregate analysis already covered all eight, so this is a retrospective check. Freeze v2 output lengths for each paired replay. The scheduler never receives the true lengths. Compare simulated baselines with the archived GPU measurements before interpreting candidate gains. Report sensitivity to slower steps. No simulator result can certify the hardware target.

Keep v4's decoder ordering. Compare an earlier prompt deadline, larger mixed batches, and larger batches gated by earned streaming time. Measure long gaps as well as average token pace. The current urgency signal uses up to 2,500 ms for a document, far beyond the desired 300 ms. Changing the scheduling objective must leave scoring untouched. Screen bounded short-request priority separately if head-of-line blocking persists.

## Candidate selection

On 801–804 we screened prompt caps 256, 512, 560, 608, 640, 704, 768, 896 and 1024. Compare v2 and frozen v4 against an earlier warning alone, a 640-token cap alone, the same cap with recovery, and a residual-aware variant. Use 640 for the comparison since the recovery version had the best mean P95 among caps with at least 99.9% development attainment. Include a bounded short-first variant. The recovery policy gives decoders a generation-only turn whenever the most delayed stream is more than 10 ms behind its cumulative pace. A request finishing during a slow mixed turn can still miss its target.

Exclude each trial's first measured active step from steady-state timing donors. The very first v4 step in seed 801 took 1,300 ms. Sampling that delay repeatedly in the middle of a warm trial would conflate two different effects. Preserve it in all hardware numbers and stress each variant separately with that delay once at the beginning. Compare nominal timing with +10% step duration and the older independent step calibration. Use five draws per seed and condition. Report draws as repeated simulations, never as independent hardware seeds.

## Why these interventions

- [Sarathi-Serve, OSDI 2024, Algorithm 3 and discussion of tile quantization](https://arxiv.org/pdf/2403.02310) gives active decoders a slot first and reports sharp cost changes for nearby batch sizes. Preserve decoder service, then measure chunk sizes rather than assuming that time per prompt token is constant.
- [FlowPrefill, introduction and design](https://arxiv.org/pdf/2602.16603) separates how often work can be interrupted from the size of a scheduled prefill. This motivates a large prompt turn followed by a decode-only turn when needed. Our synchronous experiment does not implement its runtime.
- [SLOWeave, deadline controller and limitations](https://arxiv.org/pdf/2609.07883) estimates the largest prompt chunk compatible with the earliest decode deadline. Its limitations include uneven hardware costs and calibration drift. Headroom's scoring uses average token pace per answer. Test cumulative pace with an explicit guard on observed gaps before treating that average as smooth streaming.
- [FastServe, §4.1](https://arxiv.org/pdf/2305.05920) promotes long-waiting jobs to prevent starvation. Here short prompts get preference only until a queued prompt waits 100 ms. Existing running work still goes first. This is a limited scheduling control.
- [Clockwork, scheduling discussion](https://arxiv.org/pdf/2006.02464) checks whether a larger batch can finish within the time remaining. That motivates measuring the cost of a second prompt turn. Headroom retains every arrival, including late jobs.
- [DistServe, OSDI 2024](https://arxiv.org/pdf/2401.09670) separates prompt and generation workers to reduce interference. A single T4 cannot reproduce that design. Test local scheduling first and report a lower offered load separately if capacity becomes the limiting factor.

The calibration data contain **387** mixed turns of 128–191 prompt tokens with a median step interval of 50.7 ms. For 384–511 tokens the median was 135.7 ms over 11 observations. For 544–639 it was 86.8 ms over 33 observations with at most two decoders. Only one observation fell between 640 and 671. These are gaps between scheduler calls with continuing work. They do not identify a kernel or prove that 640 is optimal. Interpolation at larger decode widths is particularly uncertain.

## What the screen found

At six requests per second, the cost model fitted on 801–804 put v4 at 779 ms on 805–808. The actual average was 590 ms. V2 replay was 240 ms versus 260 ms measured. This error is larger than our margin to the goal. Use the rank and sensitivity of the alternatives to choose a hardware test.

| Replay on 805–808 | Mean P95 (ms) | Deadline attainment | Runs passing both of 20 |
|---|---:|---:|---:|
| V2 | 240 | 93.65% | 0 |
| Frozen v4 | 779 | 99.74% | 0 |
| Earlier scheduling objective only | 717 | 99.48% | 0 |
| Fixed cap of 640 prompt tokens | 235 | 99.06% | 7 |
| Cap with recovery | 254 | 99.74% | 15 |
| Residual-aware recovery | 260 | 99.74% | 14 |
| Recovery plus short-first queue | 254 | 99.74% | 15 |

The strongest candidate kept a slot for every decoder. It allowed up to 640 prompt tokens in a mixed step. If any stream was more than 10 ms behind its cumulative target, it stopped adding new prompt work for that step. A generation-only turn lets active streams catch up. When no stream was active the native ceiling still applied. The short-first rule added little here.

The recovery candidate delivered 1,915 of 1,920 simulated responses on time, with pooled P95 of 257 ms and worst run P95 of 300.5 ms. The maximum gap was 149 ms. The same candidate failed under three alternate conditions. With 10% slower steps it reached 322 ms and 98.59%. The older calibration gave 307 ms and 98.70%. A 1.3-second first-step delay gave 753 ms and 94.43%. The original engine already performs warmup. Check coverage of long prompts and mixed batch shapes, and measure cold starts separately.

### Longer runs

Five permutations of the same 384 requests from 805–808 use seeds 941–945. Arrival times are spaced by the chosen rate with jitter. No requests are removed. This is a sensitivity analysis on reused requests. At six arrivals/s the fixed cap had 237 ms P95 and 97.97% attainment, while recovery gave 266 ms and 99.27%. Four of five recovery runs passed both. With slower steps, recovery fell to 356 ms and 97.55%. The older calibration gave 327 ms and 98.33%. At five arrivals/s, recovery passed both in all 15 runs across the three timing assumptions. The unfinished population still grew by up to two in the middle half. Lower load is a fallback, not evidence of sustained capacity at six.

### Next hardware test

Keep the serving default unchanged. Profile 512, 560, 608, 640, 672 and 704 prompt tokens with one, two, four and eight active streams, plus realistic short remainders. Record actual grants, queue time, prompt processing time, first token, longest delivery gap and token pace. Log the first active step separately without removing it from scoring. Then compare frozen v4 with the 640-token recovery candidate on fresh randomized paired runs at six arrivals/s using the same limits. Include exact and retrieved answers, delivery gaps and per-class outcomes. A gain on this template alone would still require independent mixed and burst trials.

### Reproduction

Run `python -m benchmarks.simulation.v4_tail` and `python -m benchmarks.simulation.v4_tail_load` from the repository root. These read local archives only. See [development sweep](../experiments/v4_tail_screen.csv), [check runs](../experiments/v4_tail_runs.csv), [summary](../experiments/v4_tail_summary.csv) and [extended replays](../experiments/v4_tail_load.csv). The trial policies live in the benchmark module only.
