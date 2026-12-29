# Earlier work and migration guide

Start with [the current guide](README.md) for the demo and headline measurements. Earlier studies use different workloads, scoring rules and hardware settings. Compare rows within a study.

## Finding an experiment

| Question | Evidence and methods |
|---|---|
| How did the initial implementation work? | [Technical walkthrough](technical_walkthrough.md), [early report](experimental_report.md), [measurement corrections](validation.md) |
| What did the CPU policies trade off? | [Ablations](ablation.md), [mixed protocol](mixed_protocol.md), [replication results](mixed_results.md), [transfer checks](transfer_checks.md) |
| How were the first T4 comparisons run? | [Pilot](t4_pilot.md), [protocol](protocol.md), [campaign](campaign.md), [deadlines](deadlines.md) |
| Why did v3 regress? | [Pacing protocol](paced_protocol.md), [results](paced_results.md), [regression protocol](regression_protocol.md), [diagnosis](regression_results.md), [reproduction](regression_reproduction.md) |
| What changed in v4? | [Guard design](guarded_protocol.md), [results](guarded_results.md), [expanded tests](v4_expansion.md), [findings](v4_findings.md), [tail latency](v4_tail.md), [transfer](v4_transfer.md) |
| How did calibration and overlap help? | [Slack protocol](slack_protocol.md), [results](slack_results.md), [incremental changes](v4_ladder.md), [T4 validation](ladder_gpu.md), [sustained load](capacity_results.md) |

### Design and related work

The decision records cover [project structure](adr/0001-modular-monolith-and-vllm-strategy.md), [simulator assumptions](adr/0002-simulator-and-oracle-distinction.md), [vLLM integration](adr/0003-vllm-v1-scheduler-integration.md) and [v2 calibration](adr/0004-roofline-calibration-and-adaptive-v2.md).

For background, see the [literature review](../research/literature_review.md), [comparison matrix](../research/comparison_matrix.md), [scheduling scope](../research/scheduling_scope.md), [regression review](../research/regression_review.md) and [early study draft](../research/headroom.md).

### Provenance

The [first milestones](milestones.md) and [initial experiment ledger](../experiments/LEDGER.md) cover the early build. [Progress notes](../experiments/progress.md) continue through M96. The [revision map](../experiments/published_revisions.csv) connects early archive IDs to published commits. Later trials have per-run manifests and usage ledgers under [results](../results/). See also the [GPU usage log](../experiments/colab_usage.csv).

## Migrating from the original layout

The [pre-cleanup snapshot](https://github.com/a-f-f-a-n/headroom/tree/7f6f0f0) preserves the original paths for the eight retired Colab scripts, the baseline Qwen preset and the uncalibrated L4 preset. To inspect them without changing a current checkout, run `git worktree add --detach ../headroom-m154 7f6f0f0`. Several launchers assume fixed Colab paths and depend on one another. Use the [current pilot](dashboard.md#follow-a-live-pilot) for new runs.

- Use the [benchmark directory guide](../benchmarks/README.md) for renamed modules. The six early top-level charts are now generated locally. Linked figures remain tracked.
- Custom policies should construct `BatchPlan` with keyword arguments `admit_ids`, `prefill_chunks` and `decode_ids`. The unused `preempt_ids` and diagnostic `notes` fields were removed. Preemption events remain available on the simulation result.
- The simulator no longer copies the entire prefix index into `EngineState.cached_prefix_groups`. Inspect each request's `cached_prefix_tokens` for its own cache hits. The bounded prefix cache still handles eviction.
- The unused `on_prefill_start` callback and descriptive `supports_chunked_prefill` and `guarantees_no_starvation` flags were removed. See the [tested fairness conditions](host_validation.md#admission-fairness).
- Pass `collect_queue_depth=True` to `DiscreteEventSimulator.run` to collect the queue length every ten iterations. By default the timeline is empty.
