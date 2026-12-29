# Headroom

[![CI](https://github.com/a-f-f-a-n/headroom/actions/workflows/ci.yml/badge.svg)](https://github.com/a-f-f-a-n/headroom/actions/workflows/ci.yml)
[Start here](docs/README.md) · [Download interactive demo](https://github.com/a-f-f-a-n/headroom/raw/refs/heads/main/docs/headroom-demo.zip) · [T4 benchmarks](docs/capacity_results.md) · [Architecture](docs/architecture.md) · [Live monitoring](docs/dashboard.md)

Headroom is an experimental scheduler for serving language models on one GPU with vLLM. When a long prompt arrives, the GPU has to split its time between reading that prompt and writing answers already in progress. Headroom limits how much of the prompt it reads in each batch so those answers keep moving.

**The trade-off is slower starts.** At 6 requests per second, async v4 met 61 more deadlines than stock vLLM in a 72-second T4 run. First-token P95 rose from 390 ms to 1,405 ms. Stock met the stricter capacity target through 4 requests per second. Async v4 missed the 300 ms first-token target in all three longer tests.

**Try it locally** with `python demo.py` from a checkout and open [localhost:8765](http://127.0.0.1:8765). The dashboard replays measured GPU runs using Python 3.11+ with no dependencies. [Follow the five-minute walkthrough](docs/README.md#five-minutes-with-the-project).

## What changed under load?

| NVIDIA T4 · Qwen3-0.6B · 6 req/s for 72 s | On time | Correct and on time | First token P95 | Per-token P95 | End-to-end P95 |
|---|---:|---:|---:|---:|---:|
| Stock vLLM async | 371/432 | 337 | **390 ms** | 92.9 ms | **1.934 s** |
| Calibrated v4 | 348/432 | 316 | 2,841 ms | 51.8 ms | 3.679 s |
| Async calibrated v4 | **432/432** | **388** | 1,405 ms | **44.8 ms** | 2.079 s |

**What counts as on time?** Short requests allowed 600 ms to the first token and first visible answer, 50 ms per subsequent token on average, and 5 s total. Long requests allowed 2.5 s, 60 ms and 22 s respectively. The 300 ms capacity target is a separate test.

**The advantage depends on token pacing.** Rescoring the same 432 responses per policy with looser per-token limits shrank async v4’s lead over stock from 61 to 1. All other deadlines and recorded timings stayed fixed.

| Per-token limit (short / long) | Stock | Sync v4 | Async v4 |
|---|---:|---:|---:|
| 50 / 60 ms (published) | 371 | 348 | 432 |
| 60 / 72 ms (1.2×) | 393 | 379 | 432 |
| 75 / 90 ms (1.5×) | 408 | 379 | 432 |
| 125 / 150 ms (2.5×) | 431 | 379 | 432 |

These results use one matched parcel-retrieval seed. P95 is the 95th percentile. “Correct” uses a [validated parser](docs/slack_results.md#accuracy-after-parsing). No reply matched the requested bare six digits exactly. [Reproduce the sensitivity check](docs/capacity_results.md#per-token-deadline-sensitivity) · [Admission fairness and CPU trade-offs](docs/host_validation.md#admission-fairness)

## Try it in a browser

[Download the demo ZIP](https://github.com/a-f-f-a-n/headroom/raw/refs/heads/main/docs/headroom-demo.zip), extract it and open **Headroom.html**. The replay works offline. Press play, click a scheduling decision, then switch schedulers. Under **Benchmarks**, select **6 req/s · 72 seconds** to inspect the comparison above.

[![Headroom inference monitor showing GPU utilization, cache occupancy, request queues, deadline attainment, throughput and individual scheduler decisions](docs/dashboard.png)](https://github.com/a-f-f-a-n/headroom/raw/refs/heads/main/docs/headroom-demo.zip)

To install the package and launch the demo in one command, run `python -m pip install . && headroom-dashboard`. On a GPU machine, [follow a live pilot](docs/dashboard.md#follow-a-live-pilot) with `python demo.py --live RUN_DIRECTORY`. The monitor labels replay and live data separately.

## What the benchmarks show

- **Capacity.** Stock async vLLM passed the 300 ms first-token P95 and 99% deadline targets through **4 requests/s** in the three-seed sweep and again in the longer test. Async v4 missed the first-token target in all three longer windows. [Pass criteria](docs/capacity_protocol.md)
- **Overload.** At 10 requests/s, async v4 met **140/144** deadlines versus **28/144** for stock. Mean first-token P95 rose from 856 to 2,138 ms. These short windows do not establish sustainable throughput. [Paired measurements](experiments/capacity_summary.csv)
- **Larger models.** On Qwen3-1.7B, async v4 met **29/48** deadlines versus **20/48** for stock with identical generated tokens. At 4B the counts fell to 5 and 0. All policies struggled on Azure and BurstGPT length replays. [Transfer tests](docs/capacity_results.md#transfer-tests)
- **Admission fairness.** A guard against starvation cut the longest wait from 27.54 to 21.54 seconds on Azure and changed little on BurstGPT. Only 5/48 guarded requests met all deadlines versus 4/48 without protection. [Separate T4 check](docs/host_validation.md#t4-admission-check) · [Where slow starts spent their time](docs/capacity_results.md#where-the-slowest-starts-spent-their-time)

The original T4 capacity campaign predates the [request metadata refactor](docs/architecture.md#request-metadata) and the [admission fairness change](docs/host_validation.md#admission-fairness). It covers 7,182 requests across 27 trials. A timely answer must meet its class deadlines for starting, delivering visible content, streaming and finishing. The separate 300 ms target tests responsiveness across the workload. All policies used vLLM 0.35.0, Transformers 5.25.1 and [pinned Qwen3 revisions](configs/qwen3_revisions.json). Hardware tests used one T4 per matched group. The longer and transfer probes each used a single seed.

## How it works

[Follow one request through the code](docs/README.md#follow-one-request-through-the-code) · [Read the architecture guide](docs/architecture.md)

![Headroom data flow from workloads through GPU execution or simulation to telemetry, the dashboard and paired reports](docs/architecture.svg)

1. The [workload driver](headroom/workloads/) schedules arrivals independently of completion. The [CPU simulator](headroom/simulator/) screens scheduling ideas before GPU testing.
2. The [vLLM scheduler](headroom/engine/vllm_scheduler.py) reads explicit per-request service targets, gives active answers priority and uses a measured batch-time table to budget prompt tokens. [Async v4](headroom/engine/inflight.py) tracks unfinished GPU work and corrects predictions as batches complete.
3. The [runner](headroom/engine/vllm_runner.py) records token arrival times, GPU samples and scheduler events. The [report](benchmarks/reports/capacity_report.py) verifies archive digests and matched inputs, then compares latency, answer quality and output token sequences.

### The regression that shaped v4

On identical output sequences, v2 met **89/96** deadlines and v3 met **13/96**. A partially processed prompt could consume the shared token budget before active answers got another turn. Prioritizing those answers eliminated 8,223 skipped decode opportunities in a five-seed follow-up.

| Earlier T4 study | v2 | v3 | Guarded v4 | Calibrated v4 |
|---|---:|---:|---:|---:|
| [Running-order investigation](docs/regression_results.md) | 377/480 | 145/480 | — | — |
| [Calibration study](docs/ladder_gpu.md) | 379/480 | — | 472/480 | 474/480 |

Each row uses its own matched seeds. Compare policies within a row. The [simulation audit](docs/slack_results.md#why-the-cpu-prediction-reversed) explains why the first CPU model missed the regression.

## Develop and reproduce

```bash
python -m pip install -c requirements-dev.txt -e '.[dev]'
ruff check headroom benchmarks tests scripts dashboard demo.py
pytest
```

[Run a CPU experiment](docs/cpu_demo.md) · [Rebuild the GPU reports](docs/capacity_results.md#why-seed-1601-was-repeated) · [Rebuild the offline demo](docs/dashboard.md#rebuild-the-offline-version)

### Repository map

| I want to… | Start here |
|---|---|
| Understand the scheduling decision | [vLLM adapter](headroom/engine/vllm_scheduler.py), [admission](headroom/engine/admission.py) and [pacing](headroom/engine/pacing.py) |
| Try a policy without a GPU | [Simulator](headroom/simulator/) and [policies](headroom/schedulers/) |
| Verify a result | [Benchmark commands](benchmarks/README.md), [raw runs](results/) and [derived tables](experiments/) |
| Change the monitor | [Dashboard source](dashboard/) and [replay builder](scripts/build_dashboard.py) |
| Find a previous study or an old module | [History and migration guide](docs/history.md) |

## License

Headroom uses the [MIT License](LICENSE). The [Inter font](dashboard/Inter-LICENSE.txt) and [public trace samples](configs/transfer.md) retain their own licenses.
