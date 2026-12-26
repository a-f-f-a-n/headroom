# M16 • What limits v2?

[105 CPU simulations](../experiments/ablation.csv) use 40 requests per run, five new paired seeds (801–805), 96 blocks and the same 0.6B fit. Heterogeneous and memory-constrained traffic use 3 RPS. Regime shift follows the generator's fixed three-phase schedule. Unlike the windowed saturation experiment, these scores include the full drain. Each row below reports the mean of five runs. The proposed elastic reserve halves v2's reserve below 0.1 decaying preemption pressure. The motivating observation was a small admission penalty even without preemption. No scoring or victim changes accompany this experiment.

| Variant | Mixed goodput | Regime shift goodput | Memory constrained goodput | Mean preemptions under constraint |
|---|---:|---:|---:|---:|
| Nested WAIT |1.515|0.730|0.130|2.2|
| Adaptive v2 |1.556|0.796|0.153|7.6|
| No reserve |1.587|0.987|0.202|53.4|
| No latency budget |1.556|0.770|0.159|6.2|
| LIFO victim |1.556|0.800|0.147|9.0|
| Ridge |1.556|0.810|0.178|7.0|
| Elastic |1.580|0.882|0.170|8.0|

Goodput units are compliant requests per second. Removing reserve improved goodput here but increased discarded work. Elastic minus v2 was +0.086 req/s during regime shifts (paired seed bootstrap 95% interval +0.017 to +0.140, same procedure as M15), and +0.017 under pressure (−0.019 to +0.047). Keep elastic experimental. The stationary GPU advantage previously reported for Nested WAIT did not reproduce consistently here. These workloads differ. A particular GPU cause remains unresolved.

## Predictor and fidelity checks

[Mode-held-out MAE](../experiments/prediction.csv) uses 284 historical examples from M6, M9 and M10. The class mean beat ridge in seven of eight model/workload cells. Shared-prefix was the exception, where no same-class training examples existed. A masked inference probe zeros class and thinking indicators on the fitted model. This is a sensitivity test. The training-order EMA uses weight 0.2. The 90th percentile is a conservative estimate evaluated by the same absolute error. Prompt templates may recur across modes. Termination caps censor the targets. Request IDs do not establish distinct prompt families. Natural prompt generalization needs new labeled data.

Under memory pressure ridge improved simulated goodput by about 0.025 req/s but raised mean CPU decision time from 0.133 to 0.529 ms per step in this concurrent run. This cost is excluded from simulated time. Do not infer net wall-clock gains.

[Replay](../experiments/fidelity.json) uses nine M10 0.6B diverse/regime runs with traced 62-block limits, excluding offload and 4B. The M9 batch fit was left unchanged. Mean absolute relative output throughput error was 6.85%. Output lengths and arrivals were supplied to replay, so this tests the cost model conditional on the trace. Legacy SLOs are incomparable with the new version. GPU profiling, independent end-to-end timings and hardware validation of elastic reserve are outstanding.
