# Running Headroom benchmarks

Start at the repository root with the [development dependencies](../README.md#develop-and-reproduce). Choose a question first. The commands in the first table run locally on CPU. They overwrite the corresponding generated tables or figures, so use a clean checkout.

| Question | Command | Where to look |
|---|---|---|
| How sensitive is the headline result to the streaming deadline? | `python -m benchmarks.analysis.tpot_sensitivity` | [Scored windows](../experiments/tpot_sensitivity.csv) |
| Where did slow starts spend their time? | `python -m benchmarks.analysis.ttft_tail` | [Timing breakdown](../experiments/ttft_tail.csv) |
| Did the fairness guard change GPU waits? | `python -m benchmarks.reports.admission_report` | [Matched trials](../experiments/admission_gpu.csv) |
| What happens if we reserve memory sooner? | `python -m benchmarks.simulation.reservation` | [216 simulations](../experiments/reservation.csv) |
| How did the early simulator policies compare? | `python -m benchmarks.plots.plot_results` | Six generated PNGs under `results/charts/` |

## Where to make a change

| Directory | Responsibility |
|---|---|
| [simulation](simulation/) | Construct CPU workloads, sweep policies and replay traces. [The simulator](../headroom/simulator/) implements the engine. |
| [analysis](analysis/) | Diagnose scheduling decisions, timing errors and sensitivity to scoring rules. |
| [quality](quality/) | Check tokenizers, parse answers and score correctness. [Parsing rules](../docs/slack_results.md#accuracy-after-parsing) |
| [reports](reports/) | Validate archives, pair runs and summarize outcomes. Start with [the capacity report](reports/capacity_report.py). |
| [plots](plots/) | Render charts and standalone HTML explorers from measurements. |

The top level holds GPU entry points. [campaign.py](campaign.py) defines trial settings and checks the outputs. [pilot.py](pilot.py) runs a single engine. [campaign_preflight.py](campaign_preflight.py) checks inputs and [validate_host.py](validate_host.py) runs a paired GPU comparison or checks saved evidence. [mixed_probe.py](mixed_probe.py) measures batch costs. Running a pilot or probe requires a provisioned GPU. See the [live pilot instructions](../docs/dashboard.md#follow-a-live-pilot).

## Adapting older commands

The `headroom` CLI and `python -m benchmarks.pilot` commands are unchanged. Individual study modules moved into the directories above. For example, `benchmarks.capacity_report` became `benchmarks.reports.capacity_report`. To locate another old command, run `git ls-files 'benchmarks/*/NAME.py'` with its original filename. Use [the historical snapshot](../docs/history.md) to reproduce older instructions verbatim.
