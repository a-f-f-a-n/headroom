# Evaluation protocol

## CPU traces and predeclared criteria

[Microsoft Azure LLM inference trace 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), conversation file, Splitwise (ISCA 2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sample retains the first 600 data rows, normalizing line endings. Original SHA256 2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8. Windows 0–4 are development data. Windows 5–9 are final evaluation. Keep lengths fixed. Scale relative arrival times uniformly to span 59/rate seconds. These windows preserve bursts. They are adjacent observations from one service, without text or thinking labels. Apply the same interactive defaults to all. Simulated time uses the 0.6B T4 roofline fit with 64-token blocks. No new calibration.

Screen rates 0.25, 0.5, 1, 1.5, 2, 4 and 8 RPS at 192 and 384 blocks. Compare FCFS, Nested WAIT, phase aware and adaptive v2. For each 60-request replay omit the first and last 10 arrivals from the scoring cohort. Observe cohort outcomes through drain. Measure admission, completion and departure goodput within [arrival 10, arrival 50) using zero-based indices, including carry-in. Count outstanding unscheduled work at both boundaries. Define the operating limit as the largest contiguous tested rate from the bottom with mean cohort attainment ≥90%, mean queue increase ≤1 request and no failed requests in any run. Report a bracket when possible. Do not extrapolate beyond the grid. These short finite windows cannot prove queue stability. Assess variability by resampling paired windows, never individual requests. No GPU utilization inference from simulation.

## GPU pilot (requires authorized hardware)

Use a clean Git checkout and Python 3.12 on a T4 or L4. Check live `colab usage` before allocation. Reserve 40 CU and cap cumulative follow-up at 25 CU. If usage is unavailable stop. Estimate remaining runtime from observed hourly charges with margin for download. Use only a uniquely named project runtime, download results, verify hashes, then terminate that runtime even on failure. Never purchase compute. A100/H100 need separate approval.

```bash
python -m pip install -e '.[gpu]'
python -m benchmarks.quality.tokenizer_check
for p in fcfs fcfs_instrumented nested_wait pascal_phase headroom_adaptive_v2; do
  python -m benchmarks.pilot --policy "$p" --output "results/tmp/pilot/$p" || break
done
python -c 'from pathlib import Path; from benchmarks.pilot import compare; d=Path("results/tmp/pilot"); print(compare(d/"fcfs",d/"fcfs_instrumented"))'
```

The pilot reads configs/qwen3_revisions.json and records the revision. Reuse it for every replicate. Require matching full token IDs, termination and lengths. Investigate any divergence before attributing gains. Inspect chunk grouping, actual decoded reasoning boundaries and termination. If completions are rare increase context and generation budgets together. Compare stock with instrumented FCFS to bound instrumentation cost. Rotate order by seed, use fresh processes, four warmups, fixed precision and batch settings. Test natural pressure first, then matched --kv-mib limits. Repeat only affordable key comparisons across five seeds. Use the corresponding pinned revisions for --model 1.7B and 4B. Use --workload regime_shift, shared_prefix, bursty, diverse_memory_constrained and natural_4b_pressure. Compare vLLM priority only with meaningful priority labels. Separate cross-engine results. For profiling use nsys profile --trace=cuda,nvtx,osrt around a separate short pilot, compare sampled GPU activity with request gaps and capture PyTorch operator traces where supported. Exclude profiled runs from rankings.

## M15 results

After the first grid bracketed the limit between 0.25 and 0.5 for every policy, we added 0.30, 0.35, 0.40 and 0.45 to every series. [440 runs](../experiments/sweep.csv) reuse 300 distinct arrivals across 26,400 simulated requests. At 384 blocks the last passing rate is 0.30 RPS for every policy. At 192 blocks FCFS and PASCAL-inspired pass at 0.30, Nested WAIT and adaptive v2 at 0.25. One request out of 200 shifts 90% to 89.5% at 0.30. Treat this as sensitivity to the cutoff.

At 192 blocks and 0.50 RPS, mean window P95 TTFT falls from 4.90 s (FCFS) to 1.22 s (v2). Preemptions fall from 36.4 to 0.4 per cohort. The paired departure goodput difference is +0.014 req/s, 95% percentile bootstrap interval [0, 0.042] across five windows (10,000 resamples, seed 42). All four fail the SLO target. At 384 blocks and that rate FCFS and v2 both attain 66%, with zero preemptions. Memory relief alone cannot fix the deadlines.

See [means and paired intervals](../experiments/limits.csv). At each rate the interval describes the goodput difference vs FCFS. These intervals are exploratory given adjacent windows and multiple comparisons. Queue growth counts requests waiting for their first work, excluding already started preempted work. Peak/mean KV and failures cover the full replay. P95s summarize observed completed requests. Empty latency populations use the collector's zero sentinel. One class makes cross-class fairness uninformative. Absolute limits depend on the assumed model and deadlines.

![Measured curves and nondominated goodput vs latency points](load.png)

For additional baselines, [SGLang's scheduling source](https://github.com/sgl-project/sglang/blob/v0.4.6.post5/python/sglang/srt/managers/schedule_policy.py) implements longest prefix match and DFS weighting. Both require prefix information absent here. Prioritize these for shared-prefix GPU trials. This replay uses local adaptations only. The prior literature survey remains historical. Live arXiv verification returned HTTP 403.

## M18 • Tokenizer preflight

[Snapshot pins](../configs/qwen3_revisions.json) refer to the public Qwen model repositories on Hugging Face. [CPU checks](../experiments/qwen_preflight.json) used Transformers 5.16.1 with the pinned tokenizer.json, tokenizer_config.json and config.json files. To repeat without downloading weights, use a separate environment with transformers==5.16.1 and Jinja2 and run `python -m benchmarks.quality.tokenizer_check` from the checkout. Each of the three tokenizers recognized 151668 as the closing delimiter and respected thinking mode. The boundary test used constructed partial, whitespace-only and answered continuations. It cannot establish that a generated answer is correct. The 288 template checks reuse 12 prompts per mode across eight modes and three sizes. The largest combined length including generation allowance was 3,154 tokens.

After paired stock and instrumented FCFS passes, compare `--policy headroom_adaptive_v2` and `--policy elastic_reserve` with identical settings. The experimental vLLM hook halves the integer reserve below 0.1 preemption pressure and records reserve_blocks at each sampled step. CPU tests compare this specific rule with the simulator. Full engine parity and speed remain unmeasured.

## M19 • Paired Colab pilot

From a clean repository root, authenticate the official Colab CLI and verify that a second `colab usage` process returns a balance. Ensure the same keyring is available to child processes. With CLI 0.8.1 on PATH, the following command **allocates a paid runtime**. Set `PRIOR_CU` to total follow-up spend from the ledger, including failed attempts. Use a new ignored output directory each time.

```bash
python -m scripts.colab_pair --gpu T4 --spent "${PRIOR_CU:?Set prior CU spend}" --output results/tmp/pair01
```

The runner archives committed source, validates the transfer, installs pinned vLLM and Transformers on the runtime, and starts separate stock and instrumented processes. Both use the pinned 0.6B revision, seed 42 and twelve heterogeneous requests. It checks the downloaded ZIP digest and compares full token sequences, termination, answer counts and controls. Inspect the manifest, records, summaries, trace and GPU samples in artifacts.zip. Check usage.json and confirm termination with `colab sessions`. If interrupted outside Python, use `colab stop -s NAME` only for the unique name from that run. Never use a global stop.

The runner uses a 30-minute maximum execution window, the observed account hourly rate and 80% of remaining headroom under the 25 CU cap and 40 CU reserve, less two minutes for cleanup. This estimate cannot enforce a provider-side spending limit. Reconcile the actual before/after account delta against concurrent workloads. A single pair tests instrumentation and output parity only. See the [T4 pilot](t4_pilot.md) for real runs. Use --repeat-stock to add a second stock process after instrumented FCFS.

## Pilot artifact checks after M20

Use the M19 command with a fresh output directory. The transfer now checks both the Colab filesystem root and the kernel working directory. Inspect `stage` in usage.json. A SHA-256 match establishes transfer integrity only. Require `stage: complete` before using the pair. Failed runs can include partial archives.

For new GPU samples, subtract summary.json's `monotonic_origin_s` from `monotonic_s` to align observations with request times. Sampling timestamps denote the return of the nvidia-smi query. The nominal polling delay is 200 ms plus subprocess time. Utilization is averaged by the driver, so these samples cannot resolve individual kernel execution or prove short GPU idle intervals. Missing power is recorded as null. Historical files retain their original clock conventions.
