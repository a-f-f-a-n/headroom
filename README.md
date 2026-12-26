# Headroom

How much traffic can an inference scheduler serve within latency deadlines when the KV cache is constrained? Headroom compares admission, ordering and preemption policies with paired CPU replays and an optional vLLM runner for Qwen3.

## Findings
- **[Paired T4 evaluation](docs/campaign.md).** At 6 requests/s on parcel lookups, adaptive v2 averaged 4.724 compliant answers/s vs 4.737 for stock FCFS across five paired seeds. Neither reached 90% attainment. Time per output token was the dominant constraint.


- **Simulated load limits.** Across five held-out Azure conversation windows, all four policies met the 90% target through 0.30 requests/s at 384 KV blocks. At 192 blocks the limits were 0.25–0.30. One request changed the cutoff. These short replays use a T4-calibrated 0.6B cost model.
- **Tail latency.** At 192 blocks and 0.50 requests/s, adaptive v2 reduced mean window P95 time to first token from 4.90 s (FCFS) to 1.22 s. Neither met the attainment target. The paired goodput interval included zero.
- **Reserve trade-off.** In five synthetic memory-pressure runs per variant, dropping the reserve increased mean goodput from 0.153 to 0.202 compliant requests/s and preemptions from 7.6 to 53.4 per run. The elastic alternative remains experimental.
- **Historical GPU evidence.** The old metric omitted two deadlines. Among 1,393 GPU records, 317 report an answer despite unfinished thinking. Missing finish reasons prevent exact corrected goodput.
- **[T4 pilot](docs/t4_pilot.md).** Stock and instrumented FCFS each completed seven answers in 12 requests. Five token sequences differed. The timing comparison failed the output control.

[Load curves and controls](docs/protocol.md) · [Ablations and prediction](docs/ablation.md) · [Metric audit](docs/validation.md) · [Progress](experiments/progress.md)

## CPU demonstration

From the checkout root with Python 3.12 on Linux, use a fresh output directory for each run.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -c requirements-dev.txt -e '.[dev]'
ruff check headroom benchmarks tests scripts
pytest
headroom simulate --output results/tmp/example --workload memory_constrained --requests 32 --rate 4
headroom visualize results/tmp/example/* --output results/tmp/trace.html
```

Open the local HTML file in a browser. Filter by request ID, expand a row and compare waits, preemptions and deadlines. The demo uses an illustrative constrained configuration. For the calibrated study, run the commands below from the root. They regenerate the corresponding experiment tables and plot.

```bash
headroom audit > results/tmp/audit.csv
headroom sweep
headroom report
OPENBLAS_NUM_THREADS=1 python -m benchmarks.ablate
python -m benchmarks.replay_sim_fidelity --matrix-dir results/gpu_m10 --sim-cfg-06b configs/sim_t4_qwen3_0_6b_roofline.json --out experiments/fidelity.json
```

## Implementation

Headroom generates workloads, exposes visible request state to policies, simulates batching and KV pressure, and measures deadlines. Its custom GPU scheduler changes ordering and admission inside vLLM. vLLM supplies model execution, allocation, kernels and token streaming. The simulator uses independent policy implementations. Its prefix model does not simulate real eviction. Oracle baselines have privileged length information.

See the [GPU pilot](docs/protocol.md), [artifact guide and interview questions](docs/interview.md) and [historical technical walkthrough](docs/technical_walkthrough.md). The original [experiment report](docs/experimental_report.md) and ledger retain legacy definitions.
