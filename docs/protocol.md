# Evaluation protocol

## CPU traces and predeclared criteria

[Microsoft Azure LLM inference trace 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), conversation file, Splitwise (ISCA 2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sample retains the first 600 data rows, normalizing line endings. Original SHA256 2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8. Windows 0–4 are development data. Windows 5–9 are final evaluation. Keep lengths fixed. Scale relative arrival times uniformly to span 59/rate seconds. These windows preserve bursts. They are adjacent observations from one service, without text or thinking labels. Apply the same interactive defaults to all. Simulated time uses the 0.6B T4 roofline fit with 64-token blocks. No new calibration.

Screen rates 0.25, 0.5, 1, 1.5, 2, 4 and 8 RPS at 192 and 384 blocks. Compare FCFS, Nested WAIT, phase aware and adaptive v2. For each 60-request replay omit the first and last 10 arrivals from the scoring cohort. Observe cohort outcomes through drain. Measure admission, completion and departure goodput within [arrival 10, arrival 50) using zero-based indices, including carry-in. Count outstanding unscheduled work at both boundaries. Define the operating limit as the largest contiguous tested rate from the bottom with mean cohort attainment ≥90%, mean queue increase ≤1 request and no failed requests in any run. Report a bracket when possible. Do not extrapolate beyond the grid. These short finite windows cannot prove queue stability. Assess variability by resampling paired windows, never individual requests. No GPU utilization inference from simulation.

## GPU pilot (requires authorized hardware)

Use a clean Git checkout and Python 3.12 on a T4 or L4. Check live `colab usage` before allocation. Reserve 40 CU and cap cumulative follow-up at 25 CU. If usage is unavailable stop. Estimate remaining runtime from observed hourly charges with margin for download. Use only a uniquely named project runtime, download results, verify hashes, then terminate that runtime even on failure. Never purchase compute. A100/H100 need separate approval.

```bash
python -m pip install -e '.[gpu]'
REV=$(python -c 'from huggingface_hub import model_info; print(model_info("Qwen/Qwen3-0.6B").sha)')
for p in fcfs fcfs_instrumented nested_wait pascal_phase headroom_adaptive_v2; do
  python -m benchmarks.pilot --revision "$REV" --policy "$p" --output "results/tmp/pilot/$p" || break
done
python -c 'from pathlib import Path; from benchmarks.pilot import compare; d=Path("results/tmp/pilot"); print(compare(d/"fcfs",d/"fcfs_instrumented"))'
```

Record the resolved revision and reuse it for every replicate. Require matching full token IDs, termination and lengths. Investigate any divergence before attributing gains. Inspect chunk grouping, actual decoded reasoning boundaries and termination. If completions are rare increase context and generation budgets together. Compare stock with instrumented FCFS to bound instrumentation cost. Rotate order by seed, use fresh processes, four warmups, fixed precision and batch settings. Test natural pressure first, then matched --kv-mib limits. Repeat only affordable key comparisons across five seeds. Resolve new revisions for --model 1.7B and 4B. Use --workload regime_shift, shared_prefix, bursty, diverse_memory_constrained and natural_4b_pressure. Compare vLLM priority only with meaningful priority labels. Separate cross-engine results. For profiling use nsys profile --trace=cuda,nvtx,osrt around a separate short pilot, compare sampled GPU activity with request gaps and capture PyTorch operator traces where supported. Exclude profiled runs from rankings.
