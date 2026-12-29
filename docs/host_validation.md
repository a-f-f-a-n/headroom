# Checking a new deployment

Headroom is an experimental single-GPU scheduling integration. The [hardware comparison](capacity_results.md) used T4s and Qwen3. Its timing model was fitted on Qwen3-0.6B. The following checks make it possible to measure transfer before enabling the scheduler elsewhere. The T4 studies predate the explicit request metadata integration.

## Run a paired local GPU check

Use an isolated Linux environment with a supported NVIDIA GPU, Python 3.12 and `python -m pip install -e '.[gpu]'`. Run from a clean checkout. The tool uses the local device and pinned public model downloads. It never allocates a cloud runtime.

```bash
python -m benchmarks.validate_host --output results/tmp/host-1701 \
  --workload mixed_lookup --requests 18 --rate 4 --seed 1701
```

The command starts stock async vLLM and async calibrated v4 in separate processes in seeded order, with a 30-minute timeout per process. It checks matched inputs, versions, GPU description, revision, seed, configuration and request coverage before writing `comparison.json`. Failed or incomplete runs leave their raw files for diagnosis. Existing output directories are protected from overwrite.

Choose `graded_holdout` for parcel retrieval, `mixed_lookup` for reasoning and lookups, or `azure` and `burst` for public arrival and length replays. The latter use synthetic tokens with forced output length. Their strict completion check is disabled. Repeat across rates and seeds in fresh directories. Use `--model 1.7B` or `--model 4B` and `--kv-mib` to probe different memory constraints.

Recheck saved runs without GPU access.

```bash
python -m benchmarks.validate_host --check results/tmp/host-1701/fcfs \
  results/tmp/host-1701/guarded_v4_table
```

Each report measures timing and changed outputs. Review output differences and application-specific accuracy separately. The 300 ms first-token and 99% attainment thresholds are example targets. A single passing run cannot establish maximum throughput or safe rollout. Before deployment, test representative prompts on target hardware, repeat long soaks, check cancellation and failures, and compare per-class tails. Retain stock scheduling as the fallback.

## Public trace sensitivity on CPU

Run `python -m benchmarks.service_windows` to regenerate [144 simulations](../experiments/service_windows.csv). Each source contributes nine non-overlapping 60-request windows from rows 61–600 of the [derived sample](../configs/transfer.md). This excludes the first 24 rows used by the GPU transfer tests. Windows are adjacent, so they need not be statistically independent. Each is reused across two rates, two KV capacities and both simulated policies. No real GPU is involved. The simulator models synchronous scheduling and cannot estimate async overlap.

Counts below are timely requests out of 540 per cell under the class-specific targets. The simulator assigns the long-context targets to inputs of at least 1,024 tokens. The other inputs get interactive targets. The T4 roofline configuration uses 64 tokens per KV block.

| Source | Requests/s | KV blocks | Simulated FCFS | Simulated calibrated v4 |
|---|---:|---:|---:|---:|
| Azure | 0.5 | 192 | 411 | 452 |
| Azure | 0.5 | 384 | 449 | 449 |
| Azure | 2 | 192 | 38 | 91 |
| Azure | 2 | 384 | 21 | 69 |
| BurstGPT | 0.5 | 192 | 381 | 378 |
| BurstGPT | 0.5 | 384 | 379 | 386 |
| BurstGPT | 2 | 192 | 103 | 111 |
| BurstGPT | 2 | 384 | 77 | 107 |

The simulator recorded four FCFS failures on Azure at 2 requests/s and none for v4. Failures count as misses. V4 lost three timely requests in the lower-rate, smaller-cache BurstGPT test. At the higher rate, even the best result was only 111/540. These tests expose weak operating regions and do not change the measured T4 results.

### Admission fairness

Calibrated v4 now gives the oldest eligible request first access to the available KV blocks once its wait reaches the greater of 2.5 seconds and 55% of its end-to-end deadline by default. If it still fails the admission check, the scheduler lets running requests drain before admitting newer ones. It checks the queue again each step. A context larger than the entire cache cannot trigger this protection. A pessimistic output forecast alone does not disqualify a prompt that fits. The guard changes admission order without allocating extra memory. It cannot promise completion under arbitrary preemption or indefinitely running jobs.

The [synthetic test](../tests/test_admission_fairness.py) starts with ten 25-block jobs in a 1,000-block pool, replacing one every 10 ms. With protection disabled by a high age threshold, a 900-block request stayed queued for 10,000 steps. With the default threshold it entered within ten steps of aging. This tests queue logic on CPU.

Compared with [the previous CPU results](https://github.com/a-f-f-a-n/headroom/blob/11c1852/experiments/service_windows.csv), the guard cost 12 net timely responses across 4,320 simulated v4 observations. At 2 requests/s, Azure at 192 blocks fell from 96 to 91. BurstGPT at 192 and 384 blocks fell from 117 to 111 and 108 to 107. Long-input pass totals were unchanged in each setting. This is a fairness trade-off, with no demonstrated aggregate long-input gain. The published T4 measurements predate the change.
