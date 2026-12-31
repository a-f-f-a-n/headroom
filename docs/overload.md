# When does Headroom improve timely goodput?

**Headroom delivered more timely answers on a T4 at 6 requests/s when long prompts could wait up to 2.5 seconds to start. Stock vLLM delivered more when every answer had to start within 500 ms.** Both conclusions use the same outputs. Only the definition of a timely response changes.

![Timely goodput at four additional first-token limits and at the original class limits](overload.png)

## Sustained parcel retrieval

Each cell averages three matched 72-second windows with different seeds. Timely goodput counts complete responses meeting all class deadlines per second from first arrival to final completion, including drain. P95s are averages of seed percentiles, in milliseconds. Counts pool all three seeds. The first token was also the first visible answer token.

| Offered req/s | Async scheduler | Timely req/s | Timely and correct/s | On time | First token P95 | Per token P95 | End to end P95 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Stock | 3.975 | 3.544 | 858/864 | 268 | 33.3 | 820 |
| 4 | Original v4 | 4.003 | 3.563 | 864/864 | 346 | 32.5 | 835 |
| 4 | Deadline-aware v4 | 4.003 | 3.567 | 864/864 | 298 | 30.9 | 780 |
| 5 | Stock | 4.801 | 4.307 | 1,039/1,080 | 292 | 54.7 | 1,158 |
| 5 | Original v4 | 4.966 | 4.433 | 1,080/1,080 | 668 | 44.6 | 1,334 |
| 5 | Deadline-aware v4 | 4.957 | 4.423 | 1,076/1,080 | 479 | 46.9 | 1,197 |
| 6 | Stock | 4.750 | 4.321 | 1,030/1,296 | 486 | 82.6 | 1,755 |
| 6 | Original v4 | 5.643 | 5.121 | 1,234/1,296 | 1,729 | 45.1 | 2,386 |
| 6 | Deadline-aware v4 | **5.904** | **5.303** | **1,285/1,296** | 1,320 | 48.8 | 2,057 |

At 6 requests/s the new variant gained 2.12, 1.16 and 0.18 timely answers/s over stock. The paired mean gain was **1.15/s (+24.3%)**, with a 95% bootstrap interval of 0.18 to 2.12 and a two-sided sign-flip p-value of 0.25. The exact calculation enumerates 27 seed resamples and eight sign patterns. Three seeds limit inference. Device and seed effects cannot be separated across assignments. No window spilled into the next.

### Whose latency increased?

Short requests allow 600 ms to first token and visible answer, 50 ms per subsequent token on average and 5 s overall. Long requests allow 2,500 ms, 60 ms and 22 s. At 6 requests/s, deadline-aware v4 improved both classes' deadline attainment versus stock. Compared with original v4 it recovered 62 long requests and lost 11 short ones. All 11 misses exceeded the per-token deadline.

| Scheduler | Short on time | Short first-token P95 | Long on time | Long first-token P95 | Worst start |
|---|---:|---:|---:|---:|---:|
| Stock | 559/642 | 330 ms | 471/654 | 531 ms | 1,104 ms |
| Original v4 | 642/642 | 411 ms | 592/654 | 1,928 ms | 3,395 ms |
| Deadline-aware v4 | 631/642 | 404 ms | 654/654 | 1,508 ms | 2,435 ms |

Deadline-aware v4 returned 1,154 timely correct answers versus 937 for stock. Overall [parsed](slack_results.md#accuracy-after-parsing) accuracy was 1,165 versus 1,166 correct, with four differing token sequences. Neither produced any bare six-digit matches. The benefit comes from delivery timing.

### What if the product requires faster starts?

Count only responses that also meet the additional per-request startup limit. Original class deadlines still apply. This rescoring keeps the same schedules. It does not simulate retraining or retuning for new deadlines.

| At 6 requests/s | 300 ms | 500 ms | 750 ms | 1,000 ms | Class limits only |
|---|---:|---:|---:|---:|---:|
| Stock | 4.317 | 4.699 | 4.750 | 4.750 | 4.750 |
| Original v4 | 2.870 | 4.147 | 4.575 | 4.828 | 5.643 |
| Deadline-aware v4 | 3.251 | 4.442 | 4.824 | 5.002 | 5.904 |

At 750 ms the small average gain of 0.074/s varied by seed (95% interval −0.415 to +0.526, p = 0.75). There is no reliable universal crossover. Stock is the stronger choice here if starts within 500 ms are essential. If 5 requests/s is sufficient, deadline-aware v4 at that load delivered 4.957 timely answers/s with substantially shorter waits than at 6 requests/s.

## Limits under heavier load

These are single-seed checks. Each cell gives timely responses per second and first-token P95 in seconds.

| Workload | Stock | Original v4 | Deadline-aware v4 |
|---|---:|---:|---:|
| 192 parcels at 10 req/s | 1.124 / 2.66 s | 5.543 / 5.82 s | 5.167 / 6.14 s |
| Azure lengths at 2 req/s | 0.025 / 19.92 s | 0.045 / 25.49 s | 0.024 / 21.98 s |
| BurstGPT lengths at 2 req/s | 0.075 / 11.63 s | 0.075 / 12.02 s | 0.076 / 10.96 s |

At 10 requests/s the original v4 handled overload better than the newer variant. Both imposed multi-second waits. On Azure the three policies met 1, 2 and 1 of 24 timing targets respectively. On BurstGPT all met 3/24. No policy provided responsive service on either replay. The public samples preserve lengths and relative arrivals with synthetic tokens, so answer quality is unknown.

All 10,440 measured requests completed. There were 144 deliberate length stops in the replays and zero elsewhere. Instrumented v4 reported zero preemptions. Native stock did not expose a count.

## Does this transfer to other GPUs?

Rescoring [A100](../experiments/overload_a100.csv) and [L4](../experiments/overload_l4.csv) archives uses the same latency sensitivity method. These are shorter, 48-request windows with other seeds and the earlier v4 variants. They provide no test of the new deadline-aware variant on those GPUs.

- On A100 with 4B at 64 requests/s, the device profile delivered 41.80 timely answers/s versus 24.73 for stock, even with an extra 500 ms limit. Original v4 delivered 13.81 under that limit despite meeting every class deadline. Drain time matters.
- On L4 with 4B at 4 requests/s, original v4 delivered 3.78/s under the same extra limit, stock 3.45 and the L4 profile 3.22. At 64 requests/s the original v4 still delivered 2.47/s within the limit but first-token P95 across all arrivals exceeded 5.5 s. This is a poor experience for many requests.

## Reproduce from verified results

The [plan](#plan-fixed-before-execution) in commit `7634fd1` was committed before allocation. Colab ended the first assignment during the second seed. Only the first verified group from that assignment was used. The entire second seed ran again and each sustained group used one T4. The smaller groups used a 0.8 CU minimum startup allowance in the local wrapper. The shared 17.75 CU ceiling, 40 CU reserve and timed shutdown applied throughout.

With the benchmark dependencies and pinned tokenizers, run the following from the checkout root. Append `--local PATH` to the first command for offline tokenizers in `PATH/0.6B` and `PATH/4B`.

```sh
python -m benchmarks.reports.overload results/gpu_overload results/gpu_overload_2 results/gpu_overload_3 results/gpu_overload_stress --transfer
python -m benchmarks.reports.overload_plot
```

[Per-seed and class metrics](../experiments/overload.csv) · [Means](../experiments/overload_summary.csv) · [Paired statistics](../experiments/overload.json) · [Sequence comparisons](../experiments/overload_sequences.csv)

## Plan fixed before execution

Use a T4 with Qwen3-0.6B FP16, a 960 MiB KV cache, pinned vLLM 0.35.0 and Transformers 5.25.1. Compare native async FCFS, original async v4 and the deadline-aware v4 configuration selected from [short trials](t4_phase_results.md). Both v4 arms retain the hard admission guard. Shuffle the initial order and rotate positions. Compare within a seed on one assignment, using fresh processes.

- Primary comparison at 6 requests/s. Use three fresh seeds 1901–1903. Each runs 72 seconds each at 4, 5 and 6 requests/s, separated by 9 seconds. Flag spillover. Report paired seed differences with exact bootstrap intervals and two-sided sign flips.
- Secondary stress test at 10 requests/s with 192 requests. Replay 24 [Azure and BurstGPT lengths](../configs/transfer.md) each at a nominal 2 requests/s with the same scaled timestamps. Each secondary test uses one seed. The traces force token counts, so measure timing only and report forced length stops separately.
- Primary metric is completed answers meeting all class deadlines per second including drain. Track parsed correct goodput, token sequence differences, class attainment, per-class tail latency, worst first-token delay, failures and length stops. Report throughput and latency together.
- Keep the original [class deadlines](../README.md). As a sensitivity test, additionally require each timely request to start within 300, 500, 750 or 1,000 ms. Report the resulting goodput at each budget. These are individual request limits, distinct from a run-level P95 target. No single budget defines success for every application.
