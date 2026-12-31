# Headroom

[![CI](https://github.com/a-f-f-a-n/headroom/actions/workflows/ci.yml/badge.svg)](https://github.com/a-f-f-a-n/headroom/actions/workflows/ci.yml)
[Start here](docs/README.md) · [Download interactive demo](https://github.com/a-f-f-a-n/headroom/raw/refs/heads/main/docs/headroom-demo.zip) · [T4 benchmarks](docs/capacity_results.md) · [Architecture](docs/architecture.md) · [Live monitoring](docs/dashboard.md)

Headroom is an experimental scheduler for serving language models on one GPU with vLLM. When a long prompt arrives, the GPU has to split its time between reading that prompt and writing answers already in progress. Headroom limits how much of the prompt it reads in each batch so those answers keep moving.

**At 6 requests/s on a T4, deadline-aware v4 delivered 24% more timely answers per second than stock vLLM** (5.90 vs 4.75). First-token P95 rose from 486 to 1,320 ms. When every answer also had to start within 500 ms, stock led 4.70 to 4.44. These are three matched 72-second windows per scheduler on Qwen3-0.6B. [See the startup limits, class breakdown and unsuccessful public trace replays](docs/overload.md).

**Try it locally** with `python demo.py` from a checkout and open [localhost:8765](http://127.0.0.1:8765). The dashboard replays measured GPU runs using Python 3.11+ with no dependencies. [Follow the five-minute walkthrough](docs/README.md#five-minutes-with-the-project).

## Earlier guarded comparison in the dashboard

Both v4 variants ran with the admission guard enabled. The guard never blocked backfill on this workload, so the gains cannot be attributed to it. [See the three matched runs](docs/capacity_results.md#three-seeds-with-the-admission-guard).

| NVIDIA T4 · Qwen3-0.6B · 6 req/s for 72 s per seed | On time | Correct and on time | First token P95 | Per-token P95 | End-to-end P95 |
|---|---:|---:|---:|---:|---:|
| Stock vLLM async | 1,027/1,296 | 936 | **440 ms** | 95.7 ms | **1.978 s** |
| Calibrated v4 | 928/1,296 | 854 | 4,251 ms | 52.1 ms | 5.002 s |
| Async calibrated v4 | **1,274/1,296** | **1,149** | 2,069 ms | **45.0 ms** | 2.728 s |

Counts total three parcel-retrieval seeds. Latencies average the three per-seed 95th percentiles. “Correct” uses a [validated parser](docs/slack_results.md#accuracy-after-parsing). No reply matched the requested bare six digits exactly.

**What counts as on time?** Short requests allowed 600 ms to the first token and first visible answer, 50 ms per subsequent token on average, and 5 s total. Long requests allowed 2.5 s, 60 ms and 22 s respectively. The 300 ms capacity target is a separate test.

**The winner depends on token pacing.** At the original limits, async v4 met 247 more deadlines than stock. When we loosened only the per-token limits to 2.5× and rescored the same responses, stock led by 20.

| Per-token limit (short / long) | Stock | Sync v4 | Async v4 |
|---|---:|---:|---:|
| 50 / 60 ms (published) | 1,027 | 928 | **1,274** |
| 60 / 72 ms (1.2×) | 1,110 | 1,014 | **1,274** |
| 75 / 90 ms (1.5×) | 1,184 | 1,014 | **1,274** |
| 125 / 150 ms (2.5×) | **1,294** | 1,014 | 1,274 |

[Reproduce the guarded comparison](docs/capacity_results.md#reproducing-the-guarded-run) · [Original single-seed results](docs/capacity_results.md#longer-confirmation) · [Admission fairness](docs/host_validation.md#admission-fairness)

## Try it in a browser

[Download the demo ZIP](https://github.com/a-f-f-a-n/headroom/raw/refs/heads/main/docs/headroom-demo.zip), extract it and open **Headroom.html**. The replay works offline. Press play, click a scheduling decision, then switch schedulers. Under **Benchmarks**, select **6 req/s · 72 s · guarded**. The dashboard shows the worst first-token P95 across seeds for the capacity test.

[![Headroom inference monitor showing GPU utilization, cache occupancy, request queues, deadline attainment, throughput and individual scheduler decisions](docs/dashboard.png)](https://github.com/a-f-f-a-n/headroom/raw/refs/heads/main/docs/headroom-demo.zip)

To install the package and launch the demo in one command, run `python -m pip install . && headroom-dashboard`. On a GPU machine, [follow a live pilot](docs/dashboard.md#follow-a-live-pilot) with `python demo.py --live RUN_DIRECTORY`. The monitor labels replay and live data separately.

## What the benchmarks show

- **T4 timing experiment.** Across three short runs at 6 requests/s, separate timing estimates cut mean first-token P95 from 807 to 512 ms with the same 285/288 deadlines met. The deadline-aware variant reached 287/288 at 547 ms. No variant met both targets. [Eight matched configurations](docs/t4_phase_results.md)
- **A100 transfer.** On Qwen3-4B, v4 calibrated on the A100 met **1,296/1,296** deadlines versus **1,212/1,296** for stock. Both passed the short-window test through 32 requests/s. At 64 requests/s, first-token P95 averaged 401 ms for calibrated v4 versus 309 ms for stock. [Both models and calibration results](docs/capacity_protocol.md#a100-transfer-protocol)
- **L4 transfer.** On Qwen3-4B, v4 met **848/1,296** deadlines with T4 timings and **744/1,296** with L4 timings, versus **288/1,296** for stock. No policy passed both targets at 4 requests/s. On 0.6B, L4 calibration raised v4’s passing rate from 16 to 48 requests/s, tying stock. [L4 results](docs/capacity_protocol.md#l4-transfer-results)
- **T4 capacity.** Stock async vLLM passed the 300 ms first-token P95 and 99% deadline targets through **4 requests/s** in the three-seed sweep and again in the longer test. Async v4 missed the first-token gate at all three rates in the guarded rerun. [Pass criteria](docs/capacity_protocol.md)
- **T4 overload.** At 10 requests/s, async v4 met **140/144** deadlines versus **28/144** for stock. Mean first-token P95 rose from 856 to 2,138 ms. These short windows do not establish sustainable throughput. [Paired measurements](experiments/capacity_summary.csv)
- **Larger models on T4.** On Qwen3-1.7B, async v4 met **29/48** deadlines versus **20/48** for stock with identical generated tokens. At 4B the counts fell to 5 and 0. All policies struggled on Azure and BurstGPT length replays. [Transfer tests](docs/capacity_results.md#transfer-tests)
- **Admission fairness.** A guard against starvation cut the longest wait from 27.54 to 21.54 seconds on Azure and changed little on BurstGPT. Only 5/48 guarded requests met all deadlines versus 4/48 without protection. [Separate T4 check](docs/host_validation.md#t4-admission-check) · [Where slow starts spent their time](docs/capacity_results.md#where-the-slowest-starts-spent-their-time)

The original T4 capacity campaign predates the [request metadata refactor](docs/architecture.md#request-metadata) and the [admission fairness change](docs/host_validation.md#admission-fairness). It covers 7,182 requests across 27 trials. A timely answer must meet its class deadlines for starting, delivering visible content, streaming and finishing. The separate 300 ms target tests responsiveness across the workload. All policies used vLLM 0.35.0, Transformers 5.25.1 and [pinned Qwen3 revisions](configs/qwen3_revisions.json). The T4 tests used one GPU per matched group. The original longer and transfer probes each used a single seed. The separate guarded rerun covers 9,720 requests across nine trials.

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
