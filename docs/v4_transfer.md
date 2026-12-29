# Headroom v4 | The first 300 milliseconds

**Result.** V4 met both targets on shared prefixes and on one of two ordinary mixed runs. It missed them on the larger models and under memory pressure. Keep v2 as the default. The best experiment to run next is a v4 scheduler that reads more of a prompt at once, then lets active answers catch up. That change has passed a simulation screen only.

## 17 verified T4 trials

Each cell gives **first-token P95 in milliseconds** and **requests meeting every deadline**. Lower latency and higher counts are better. To pass both at these sample sizes, a run needs P95 below 300 ms and zero misses. Each row has one seed shared by three schedulers. Rows use different workloads or hardware settings.

| Workload | Stock vLLM | Adaptive v2 | Guarded v4 |
|:---|---:|---:|---:|
| Mixed, 4/s | 1,339 · 17/18 | **224 · 18/18** | 329 · 18/18 |
| Shared prefix, 8/s | **129 · 24/24** | **125 · 24/24** | **195 · 24/24** |
| 1.7B parcel, 6/s | 516 · 32/48 | 525 · 33/48 | 761 · 38/48 |
| 4B parcel, 6/s | 7,235 · 3/48 | 7,747 · 3/48 | 10,594 · 3/48 |
| Tight cache, 12/s | 8,458 · 16/96 | 9,472 · 53/96 | 10,895 · 52/96 |

All 738 requests across the 17 trials finished without truncation. Qwen3-0.6B was used unless marked. Cache limits in row order were 960, 768, 768, 768 and 256 MiB. The earlier eight-pair 0.6B parcel test remains the primary comparison at six arrivals/s. There, v4 achieved **648 ms and 763/768** versus v2's **264 ms and 719/768**. Neither met both targets.

- **1.7B** explains the tradeoff. V4 cut average-token-pace misses from 15 to 9 and added one late start. Its longest delivery gap fell from 417 to 205 ms. The net gain was five timely answers. Each policy got 37 exact answers.
- **4B** had at least 43 token-pace misses per policy. Each produced 41 exact answers. Measure the rate that this model can serve before tuning for 300 ms.
- **Tight cache** exposed a queue problem. V4 eliminated v2's five preemptions and cut the longest gap from 534 to 137 ms. All 44 v4 misses involved a late start. Each policy retrieved 84 correct tags but gave zero exact answers.

## The two remaining trials

With a different mixed seed, standard v4 reached **267 ms and 18/18**. Adaptive reasoning reached **289 ms and 17/18**. Exact answers fell from seven to six, with two changed outputs. None of the six reasoning requests reached its assigned cap. The experiment cannot isolate the effect of forcing reasoning to stop. First visible answer P95 was 16.95 versus 16.61 seconds. A fast first token can still leave users waiting for an answer.

## Audit and reproduction

The campaign ran on one T4 for 55 minutes 12 seconds including installation, retries and cleanup. At 1.32 units/hour the wall-time estimate is 1.2144 units. Colab's balance moved from 194.89 to 193.73. After shutdown Colab reported zero assignments and zero usage rate. There were no additional GPU runs of the proposed recovery policy.

The run used the f530de3 pilot archive, vLLM 0.35.0, Transformers 5.25.1 and pinned Qwen3 weights. A stalled local command was replaced with a sequential remote queue before the first trial. The shared-prefix group originally requested 8,192 context tokens, needing 896 MiB of FP16 KV. After a startup failure all three used 2,048 tokens, comfortably above the 823-token maximum including generation. One 4B startup timed out and was retried with cached weights. The last thinking trial needed a rerun after the JSON writer failed on a vLLM configuration object. Its manifest records the base archive. The ledger records the patched file digest, matching 44146d1. Only summary serialization changed. Each of the 17 settings contributes exactly one complete run.

We checked archive integrity, source and launch controls, input equality, timestamps, first visible answers, model revisions, GPU samples, completion, exact scores and changed output sequences. Outputs agreed across all schedulers on shared prefixes, both model-size rows and the pressure row. On the first mixed seed, four of 18 sequences differed between v2 and v4. Both gave 12 exact answers. The shared-prefix task has no answer key. Stock vLLM has no custom preemption counter.

Run `python -m benchmarks.reports.v4_transfer_report results/gpu_v4_transfer` in the pinned tokenizer environment. Add `--local TOKENIZERS` to use local snapshots. See the [summary](../experiments/v4_transfer.csv), [full report](../experiments/v4_transfer.json), [ledger](../results/gpu_v4_transfer/usage.json), [archive](../results/gpu_v4_transfer/artifacts.zip) and [latency study](v4_tail.md).
