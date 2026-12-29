# Testing simulation and workload limits

## Can a change in traversal reproduce the failure?

[Order probe](../experiments/order_probe.csv) · [Earlier replay](../experiments/parcel_probe.csv)

The published simulator allocates active decoders first. We added a separate replay that builds a single running queue using Headroom's vLLM victim score. With decoder priority off, allocate work in that order against one shared limit, then admit new work. With decoder priority on, move eligible decoders to the front before allocating. Simulated memory, timing and admission logic otherwise stay the same. The controls preserve all 96 measured arrival times and output lengths. The policy cannot read target lengths.

| Relative prompt cost | Running order | Decode slots omitted by planner | All timing targets met |
|---|---|---:|---:|
| 100% | Victim score | 1,966 | 16 |
| 100% | Decoders first | 0 | 84 |
| 65% | Victim score | 147 | 94 |
| 65% | Decoders first | 0 | 96 |

The first change recovers much of the original 84 predicted versus 13 measured discrepancy for v3. The original simulation still predicts just 16 v2 passes against 89 measured. Adjusting the prompt coefficient to a value fitted on development data makes v2 closer and v3 far worse as a prediction. No parameter setting here reproduces the original pair. This is a diagnostic about propagation of errors, not a replacement calibration. The simulator still estimates batch cost, makes different admission decisions, lacks worker execution and omits host timing.

## What changes with traffic from actual services?

[Sample and attribution](../configs/transfer.md) · [Run data](../experiments/transfer.csv) · [Summary](../experiments/transfer_summary.csv)

We took 600 new Azure conversation requests and 600 positive-length BurstGPT records. Each source contributes ten adjacent windows of 60 requests. Rescale gaps within a window to span 59/rate seconds, preserving relative bursts. Cross rates 0.3, 1 and 4/s with 128 and 384 blocks of 64 tokens. Replay each configuration with six policies, giving 720 runs. These use the **original** simulator and decode-first logic. All requests use the generic trace defaults of 1 second to first token, 50 ms per token, 10 seconds total and no first-answer deadline. Treat accuracy and task identity as unknown.

| Source | KV blocks | V2 compliant/s | V3 compliant/s | V2 pauses/run | V3 pauses/run |
|---|---:|---:|---:|---:|---:|
| Azure | 128 | 0.100 | 0.147 | 122.8 | 10.1 |
| Azure | 384 | 0.132 | 0.146 | 2.0 | 0.0 |
| BurstGPT | 128 | 0.222 | 0.242 | 2.7 | 2.7 |
| BurstGPT | 384 | 0.208 | 0.215 | 0.1 | 0.0 |

These are unweighted means over 30 complete runs per cell. On BurstGPT at 128 blocks, the PASCAL adaptation had higher mean deadline attainment (52.4% vs 49.8% v3) at similar goodput, with 25.6 interruptions/run. At 128 blocks on Azure, v2 lost about 391,303 tokens of cached work per run versus 30,062 for v3. The simulator counts a terminal eviction as lost work and terminates after 51 interruptions of one request. Mean failed arrivals per run were 0.5 and zero respectively in that cell. Large memory effects in this model coexist with zero preemptions in the original parcel pair. Adjacent windows and different per-source length distributions preclude treating this as an independent user sample or a hardware ranking.

## Are the reasoning misses the same examples?

[Paired IDs](../experiments/mixed_transitions.csv) · [Observed stream gaps](../experiments/stream_audit.csv)

The earlier mixed comparison had 30 reasoning inputs per policy. Fourteen passed on both, ten failed on both, and six switched pass status (three each way). Sixteen reasoning outputs changed token sequences. Four of the six switches coincided with changed outputs. Among the two switches with identical tokens, one favored each policy. All first generated tokens were timely. Neither version missed the average token-speed target on any reasoning stream, even though 13 of 30 missed the first visible answer target. Measuring aggregate timing alone conceals both the identity and nature of these failures.

## Reproduce locally

Use the development environment from the repository root. The public data subset is already included. Run these without a GPU.

```bash
python -m benchmarks.analysis.stream_audit
python -m benchmarks.simulation.mixed_transitions
python -m benchmarks.simulation.transfer
python -m benchmarks.analysis.order_probe
```
