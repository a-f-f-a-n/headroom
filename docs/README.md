# Headroom guide

Headroom changes how vLLM shares one GPU between reading new prompts and writing answers already in progress. A long prompt can make every active answer pause. Giving those answers priority helps them stream steadily, but the next person in line may wait longer.

[Latest overload results](overload.md) show when the gain in timely answers is worth the longer wait for the first token. The dashboard replays the earlier guarded comparison.

## Five minutes with the project

1. From the checkout root, run `python demo.py` and open [the monitor](http://127.0.0.1:8765). It replays recorded T4 measurements locally. No GPU or package installation is needed.
2. In **Benchmarks**, choose **6 req/s · 72 s · guarded**. Stock vLLM met 1,027 of 1,296 deadlines and async v4 met 1,274. The dashboard shows the worst first-token P95 across three seeds, 478 ms for stock and 2,436 ms for async v4. [Check the effect of changing the deadlines](capacity_results.md#guarded-deadline-sensitivity).
3. Return to **Monitor** and select a mixed scheduling decision. Find how many tokens went to new prompts and how many went to active answers. The monitor uses a separate, shorter run. [See how replay and live mode differ](dashboard.md).
4. Read [the regression investigation](regression_results.md#what-went-wrong). It explains how the same generated answers could meet 89 deadlines with one scheduler and only 13 with another.

## Read a result

| Term | What it measures |
|---|---|
| Prefill / decode | Reading input tokens / generating the next output token for an active answer |
| KV cache | GPU memory holding reusable attention state for tokens the model has processed |
| TTFT / TTFAT | Wait from arrival until the first output token / the first visible answer content |
| TPOT | Average time per subsequent output token within one request. An average can hide a long pause. |
| P95 | The 95th percentile. About five requests in a hundred take longer. |
| Deadline attainment | Share of offered requests that pass the required checks. A timely answer may still be wrong. |
| Goodput | Requests meeting the study's success criteria per second. Check whether the study requires correctness. |

The [capacity protocol](capacity_protocol.md) defines the separate 300 ms P95 and 99% attainment targets. For the full results, see [capacity and larger models](capacity_results.md), [the fairness check](host_validation.md#t4-admission-check) and [answer scoring](slack_results.md#accuracy-after-parsing).

## Follow one request through the code

| Step | Start here | What to look for |
|---|---|---|
| Submit | [Pilot](../benchmarks/pilot.py) and [runner](../headroom/engine/vllm_runner.py) | Arrivals, service targets and observed token times |
| Choose work | [Scheduler](../headroom/engine/vllm_scheduler.py) | [Admission](../headroom/engine/admission.py) checks memory. [Pacing](../headroom/engine/pacing.py) limits prompt work. |
| Track overlap | [In-flight batches](../headroom/engine/inflight.py) | How observed completions correct estimated GPU work still waiting |
| Score | [Collector](../headroom/metrics/collector.py) | Timing checks, completion status and counts |
| Verify | [Report](../benchmarks/reports/capacity_report.py) | How archived [runs](../results/) become [tables](../experiments/) |

For request metadata and a diagram, see [architecture](architecture.md). The [CPU simulator](../headroom/simulator/engine.py) is a separate implementation. Its results are estimates. [Why the simulator once picked the wrong winner](slack_results.md#why-the-cpu-prediction-reversed) illustrates the risk.

## Choose a next step

- **Try a policy locally** with the [CPU walkthrough](cpu_demo.md).
- **Reproduce a measurement** using the [benchmark command guide](../benchmarks/README.md) and [trace provenance](../configs/transfer.md).
- **Check another GPU** using [host validation](host_validation.md). Review the [live pilot setup](dashboard.md#follow-a-live-pilot) before allocating hardware.
- **Find an earlier study or migrate old code** using [the history and migration guide](history.md).
