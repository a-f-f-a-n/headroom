# Can measured step costs improve v4?

**Keep guarded v4 as the reference.** A timing table reduced large underestimates on another T4 session. In CPU replay, online correction cut first-token P95 by 77 ms at six requests/s but lost 32 timely answers. No new policy met both 300 ms first-token P95 and 99% attainment at that rate. These are offline experiments. No new T4 assignment was used.

## What changed

[Inference engine comparison](https://github.com/GuyOnWifi/vllm-ladder/tree/94621b348442bbf46ed738a544de6bb1a280d1e2) inspired the simple page reserve, separate step probe and overlap comparison. All new policies remain opt-in within v4. The previous T4 results are [reported separately](slack_results.md).

We trained a mixed-step lookup table on 1,732 continuous prefill-plus-decode turns from the first archived T4 session (1201–1204). For each combination of prompt length, decoder count and cache occupancy, we use 32 nearest observations, adjust prompt cost by the prior 0.1897 ms/token slope and take the 60th percentile. A cumulative maximum enforces nondecreasing latency with prompt work. Lookup interpolates between 32-token knots. Beyond 1,024 tokens we extrapolate at 0.25 ms/token. Decoder counts above 16 incur an extra 1.26 ms each. Both extrapolations are assumptions.

The archived scheduler logged occupancy after allocation. We use the previous contiguous step's measurement to avoid looking ahead. New traces also record occupancy before scheduling. The observations measure intervals between scheduler steps, including dispatch overhead. They are specific to synchronous T4 serving of Qwen3-0.6B.

| Second assignment, 1,520 mixed turns | Mean absolute error | Mean bias | P95 of actual minus forecast |
|---|---:|---:|---:|
| Original v4 formula before its safety margin | 11.98 ms | +1.33 ms | 25.54 ms |
| Table before online correction | 13.62 ms | +9.83 ms | 12.49 ms |

The table overestimated 72.8% of steps. Its lower tail risk comes at a cost in average accuracy. The [size breakdown](../experiments/v4_cost_check.csv) shows the largest bias above 256 prompt tokens. The second session (1205–1208) was separate from fitting, but these traces had been inspected in prior work. Fresh GPU confirmation remains necessary.

## Paired scheduling results

Every policy saw the same 96 arrivals per seed. We resampled earlier parcel lengths with jitter on seeds 1301–1312. The CPU simulator used synchronous running order and empirical step-time donors from the second T4 session, separate from table fitting. The table guided decisions only. It did not determine simulated elapsed time. Means below are over 12 run-level P95s and 12 run-level timely throughputs. Timeliness requires all deadlines. Synthetic responses cannot measure answer accuracy.

| Six requests/s, 137 KV blocks | Timely /1,152 | TTFT P95 ms | TPOT P95 ms | Timely/s |
|---|---:|---:|---:|---:|
| FCFS | 1,055 | 272 | 68.98 | 5.430 |
| Adaptive v2 | 1,061 | 272 | 66.91 | 5.461 |
| Guarded v4 | 1,144 | 981 | 50.86 | 5.820 |
| Slack-gated v4 | 1,110 | 378 | 52.76 | 5.707 |
| Table | 1,135 | 1,021 | 52.59 | 5.737 |
| Online | 1,112 | 904 | 52.59 | 5.652 |
| Online with one page per stream | 1,112 | 904 | 52.59 | 5.652 |
| Online with hybrid reserve | 1,112 | 904 | 52.59 | 5.652 |

At four arrivals/s all eight policies met every deadline. At six arrivals/s with just 80 KV blocks, the online, one-page and hybrid policies delivered 1,090, 1,089 and 1,093 timely answers respectively. Frozen v4 delivered all 1,152. FCFS had one preemption at normal capacity and six under pressure. The other policies had none. All 288 trials completed without request failures. [Trial rows](../experiments/v4_ladder.csv) · [All settings](../experiments/v4_ladder_summary.csv)

In a separate [80-run exploratory sweep](../experiments/v4_credit.csv) on seeds 1401–1408, we tested three fractions of accumulated credit and three safety buffers. Spending 75% with an 8 ms buffer gained four timely responses over v4 (766 versus 762), while first-token P95 increased from 1,155 to 1,519 ms. All nine variants lost timely throughput. None advanced to GPU.

## Using the experiments

Use the registered names with the simulator's `batch_construction="vllm_exact"` or the synchronous `benchmarks.pilot --policy` option.

- `guarded_v4_table` protects decoders first. The least available stream time determines how much prompt work fits. Binary search finds the largest feasible chunk. Credit equals the number of grants times the target interval minus elapsed time. Extra credit is capped at two target intervals. In debt the controller can run decode-only turns. Without active decoders the full budget is available.
- `guarded_v4_online` also tracks prediction errors on actual mixed grants. It uses 20% of each new residual clipped to [−12, 35] ms. It ignores disconnected streams and resets after a one-second gap.
- `guarded_v4_page` uses the online controller with one KV block per running request held in reserve during admission. `guarded_v4_hybrid` applies that floor alongside adaptive reservation and predicted growth. Empty engines retain the progress safeguard.

Rebuild from the repository root with the development dependencies installed.

```sh
python -m benchmarks.analysis.v4_calibrate
python -m benchmarks.simulation.v4_ladder
python -m benchmarks.simulation.v4_credit
ruff check headroom benchmarks tests scripts
pytest
```

### GPU tools and follow-up validation

The [controlled probe](../benchmarks/mixed_probe.py) runs on an already provisioned GPU. It injects a prompt after the background streams have started generating, records actual token grants and preserves mismatches as unmatched trials. The grid contains 104 requested shapes per repetition, filtering by estimated T4 capacity. It varies context, decoder count and prompt length. Cache occupancy is measured, not independently controlled. Use `python -m benchmarks.mixed_probe --output results/tmp/mixed --repeats 3` with the pinned GPU dependencies.

For overlap experiments, `python -m benchmarks.pilot --policy headroom_adaptive_v2 --async-scheduling --output results/tmp/overlap` selects the [native async hooks](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/async_scheduler.py). Stock and instrumented FCFS also support the flag. V4 pacing stays synchronous because overlapping dispatch intervals cannot measure completed GPU work. Async grants may include in-flight or discarded tokens. Validate output IDs and completion clocks separately before comparing speed. Both tools were subsequently tested in the [T4 follow-up](ladder_gpu.md).
