# Headroom | When does v4 help?

**Keep v2 as the default.** Guarded v4 kept more answers flowing smoothly on a busy T4. People waited longer for the first word. A service that values fast starts should weigh that cost before switching.

## Measured on one T4

Eight pairs of Qwen3-0.6B trials used the same 96 parcel questions per pair, six arrivals per second, 960 MiB of cache and randomized policy order. The deadlines cover starting, streaming and finishing each answer. Goodput counts responses that met every applicable deadline, even when the answer was wrong.

| Measure | Adaptive v2 | Guarded v4 |
|:---|---:|---:|
| On time out of 768 | 719 | 763 |
| Short questions on time | 396 | 407 |
| Documents on time | 323 | 356 |
| Timely responses per second | 5.562 | 5.868 |
| First-token P95 | 264 ms | 648 ms |
| Time per output token P95 | 58.4 ms | 48.8 ms |
| Longest observed delivery gap | 248 ms | 157 ms |
| Strict six-digit answers correct | 0 | 0 |
| Correct tag retrieved | 707 | 708 |

Rates and P95s are averages across runs. V4 won on timely throughput in seven pairs. The mean gain was 0.306/s (+5.5%). The paired seed bootstrap 95% interval was +0.156 to +0.478/s and the two-sided sign-flip p-value was 0.0156. All six planned checks passed. There were no failures, truncations or v4 decoder skips. One of 768 output sequences changed. Neither policy faced evictions here. Scheduling time averaged about 0.30% of elapsed time on v4 versus 0.26% on v2.

## Did people get the right tag?

The model usually wrote a sentence around the number. The original checker required exactly six digits. A separate retrieval check accepted the right code with no conflicting six-digit code.

After inspecting outputs, we tested a stricter client parser that accepts only a bare code or one standard sentence naming the requested parcel. It accepted 765 responses per policy. **703 v4 responses and 663 v2 responses were both correct after parsing and on time.** This exploratory count excludes parser latency. Validate on fresh prompts before using it. Strict accuracy remains zero and gives little evidence about quality preservation.

\newpage

## What happened under more pressure?

V4 reserves time for answers already streaming. It estimates remaining work from recent completions of the same type and looks ahead 64 reasoning tokens or 128 other tokens at most. It considers cache reuse, repeated interruptions and the cost of rebuilding work when deciding what to pause. These mechanisms were tested together. The projection control disables only predicted cache growth.

The table shows **simulated** timely responses per second averaged over two model profiles, two cache sizes and three windows. We reused development seeds while adjusting the forecast horizon. Azure and BurstGPT supply lengths and timing only. The public windows were rescaled to two requests/s.

| Traffic | v2 | v4 | v4 without projection |
|:---|---:|---:|---:|
| Changing mix | 0.350 | 0.453 | 0.436 |
| Shared prefixes | 2.715 | 2.730 | 2.770 |
| Synthetic bursts | 1.158 | 1.117 | 1.161 |
| Tight memory | 0.096 | 0.117 | 0.118 |
| Azure | 0.018 | 0.031 | 0.025 |
| BurstGPT | 0.038 | 0.041 | 0.042 |

- In the changing mix, timely reasoning answers rose from 31 to 50 of 120 (+15.8 percentage points). The PASCAL adaptation beat v4 on the smaller profile, 0.605 versus 0.590. V4 led on the larger profile at 0.316. These are simplified policy adaptations.
- Under tight memory, interruptions fell from 86 to 45 (48% fewer) and rebuilt tokens from 93,671 to 43,500 (54% fewer). Without projection, v4 had 78 interruptions. Saving work did not always increase timely throughput.
- On Azure, interruptions fell from 594 to 9 and failures from two to zero. Just 4.4% of requests met every deadline on v4. Scheduling alone did little to resolve overload.
- In a separate parcel burst replay, v4 averaged 93.9 timely answers versus 65.2 out of 96. Outstanding burst work took 2.53 versus 1.64 seconds to clear.
- Both policies passed the longer 384-request screen only at 2/s across all three windows. At 4/s v4 met all 576 middle-window deadlines, but one backlog grew by four. Neither passed at 6, 8, 12 or 16/s. Short hardware trials cannot establish sustained capacity.

The 25% throughput and 10% first-token targets failed on hardware. The 20-point reasoning and 50% interruption targets also fell short in simulation. Simulated scheduling overhead exceeded 1% for shared prefixes and tight memory. Keep the growth forecast under pressure and test reducing it during bursts on fresh seeds before changing defaults.

\newpage

## Separate CPU answer checks

We ran the Q8_0 weights of Qwen3-0.6B through llama-cpp-python 0.3.38 on CPU. All modes used greedy sampling. The eight math items are the first GSM8K test questions. The four LongBench MultiFieldQA-en items have the shortest distinct contexts. The ordinary cap was 96 tokens. Thinking used 1,024 tokens on math only.

| Mode | Finished visible answers | Changed texts vs baseline |
|:---|---:|---:|
| Baseline | 5/12 | 0 |
| 8-bit key and value cache | 6/12 | 5 |
| Prompt lookup drafts | 5/12 | 2 |
| Thinking on math | 3/8 | 8 |

All scored zero by normalized exact match. A truncated response or unfinished thought never counts as a complete answer. Extra explanation can fail exact matching even when it contains a valid answer. Prompt lookup used up to three matching tokens and three draft tokens. Two document outputs changed, so equivalence remains unresolved. These small checks establish neither quality parity nor GPU speed. Keep these modes experimental.

## Evidence and scope

The T4 archive records source 3bf98d7, seeds 801–808, vLLM 0.35.0 and Transformers 5.25.1. The run lasted 1,511 seconds including setup and teardown. At 1.32 compute units per hour, that is an estimated 0.554 units. The recorded balance moved from 195.44 to 195.00. The runner requested shutdown. The account balance can update asynchronously.

The simulator now counts actual grants after eviction and credits shared-prefix reuse on admission. Compare policies within the current files. Earlier replay CSVs remain historical snapshots. The new 0.6B and 1.7B profiles are approximations. Larger-model hardware transfer, mixed reasoning, pressure and adaptive thinking are follow-up questions.

**Where to look.** The paired results are in guarded_gpu.csv and guarded_gpu.json. The parser counts are in v4_format.csv. The v4_summary.csv table separates model profiles, policy adaptations, per-class totals and the range of paired seed differences. The individual trials in v4_synthetic.csv and v4_public.csv retain all cache sizes and failures. The Colab notebook opens with saved data and has a separate disabled-by-default GPU section.
