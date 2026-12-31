# Why L4 calibration lost 104 deadlines on Qwen3-4B

The timing table changed how often v4 allowed new prompts to share a batch with active answers. On the L4, both variants met every per-token deadline. The L4 table left more requests waiting for their first token. The [original experiment](capacity_protocol.md#l4-transfer-results) used three matched seeds on one device with the same generated token sequences for both v4 variants on 4B.

## Where the delay appeared

| L4, 4B, 1,296 requests per variant | T4 table | L4 table |
|---|---:|---:|
| Met all deadlines | 848 | 744 |
| Mean arrival to first schedule | 950.6 ms | 1,142.0 ms |
| Mean first schedule to first token | 383.8 ms | 391.3 ms |
| Median estimated queued work on contested steps | 13.1 ms | 39.8 ms |
| Contested steps allowing zero prompt tokens | 1,694/2,561 (66.1%) | 2,353/2,785 (84.5%) |
| Prompt tokens processed alongside ready decoders | 123,589 | 60,838 |

About 96% of the 199 ms increase in mean first-token latency preceded first scheduling. Of 169 requests that lost deadline compliance, 126 were interactive and 43 were long-context. Of 65 that gained compliance, 64 were interactive and one was long-context. The net loss was 62 interactive and 42 long-context requests. Neither variant preempted requests or triggered the age-based admission block.

Contested steps are logged as mixed or recover after warm-up. Each had one batch in flight. The two policies produced different sequences of batches, so the step counts describe behavior and cannot isolate causality.

## How a timing estimate changes the decision

[InflightGuard](../headroom/engine/inflight.py) projects the end of pending work. [CalibratedGuard](../headroom/engine/pacing.py) subtracts the pending time from the tightest active decoder's target plus accumulated credit. The same profile prices the next chunk. If no positive chunk fits, only decodes can proceed. A short request has a 50 ms average per-token target. With zero earned credit and 40 ms pending, only 10 ms remains. The fitted L4 4B table prices even a 32-token mixed step with one decoder at about 42 ms. This example illustrates the rule. Actual credit varies.

The effect reverses for L4 0.6B. Estimated median backlog drops from 51.7 to 4.1 ms, mean time to first scheduling drops from 101.5 to 18.7 ms and the passing rate rises from 16 to 48 requests/s. On A100 4B the estimated median backlog drops from 45.6 to 2.3 ms. A faster measured result alone cannot establish a more accurate predictor.

## An independent check using existing probes

The [fitter](../benchmarks/device_profile.py) extrapolates the zero-prompt point from mixed steps starting at 32 and 64 prompt tokens. It pools context lengths. The [probe](../benchmarks/mixed_probe.py) also recorded synchronous decode-only steps. For one continuing decoder, each profile contains 884 pure gaps. Compare the estimated zero-prompt cost with the median observed gap. For an alternative prediction, hold out one run and average the other two runs' medians on the same device and model. Repeat for each run.

| Model and device | Extrapolated cost | Observed median gap | Mean absolute error | Other runs' mean absolute error |
|---|---:|---:|---:|---:|
| 4B L4 | 39.54–40.73 ms | 35.46–35.59 ms | 4.68 ms | 0.09 ms |
| 4B A100 | 2.40–2.57 ms | 9.61–9.70 ms | 7.14 ms | 0.06 ms |
| 0.6B L4 | 3.63–5.57 ms | 7.66–7.73 ms | 3.25 ms | 0.04 ms |
| 0.6B A100 | 2.13–2.68 ms | 3.70–3.75 ms | 1.33 ms | 0.03 ms |

These gaps include host work. The three runs reuse a synthetic probe design and one device per GPU type. This measures repeatability for a single decoder. It cannot tell us the remaining time of an asynchronous batch, or how many deadlines changing the estimate would recover. The L4 4B gap is still around 35 ms, so correcting a 5 ms bias alone may leave the same decision.

## Next experiment

1. Measure pure decode directly for every supported decoder count. Keep mixed costs separate and check residuals by context length. Compare with [Vidur](https://arxiv.org/pdf/2405.05465), which profiles prefill and decode attention separately and models context dependence.
2. Log batch issue, completion, remaining backlog, decoder credit and prompt budget. Compare predicted remaining work with completion time at the decision point. Consecutive asynchronous dispatch gaps cannot measure this.
3. Hold the workload fixed and independently switch the backlog estimator and mixed-step curve in a two-by-two test. Keep the age guard on. Include stock and a tuned fixed chunk baseline. [Sarathi-Serve](https://arxiv.org/pdf/2403.02310) motivates profiling chunk sizes, including tile boundaries. [vLLM's tuning guide](https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill) describes the first-token versus inter-token trade-off.
4. Select on fresh seeds using timely correct responses, per-class misses and first-token P95. Require the existing 99% and 300 ms gates before claiming capacity. [DistServe](https://arxiv.org/pdf/2401.09670) motivates checking both phases when measuring goodput. Its disaggregated design differs from this single-GPU setup.

Run `python -m benchmarks.analysis.transfer_pacing` from the repository root to verify both archive digests and reproduce the diagnostics. No GPU is needed.
