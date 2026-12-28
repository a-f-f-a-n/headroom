# Headroom

## TL;DR

| Policy on T4 | Earlier regression passes /480 | New passes /768 | TTFT P95 | TPOT P95 | Timely/s |
|---|---:|---:|---:|---:|---:|
| v2 | 377 | 601 (78.26%) | 469 ms | 79.5 ms | 4.59 |
| v3 | 145 | — | — | — | — |
| Guarded v4 | — | **736 (95.83%)** | 1,196 ms | **52.4 ms** | **5.42** |
| Slack-gated v4 | — | 684 (89.06%) | 694 ms | 56.4 ms | 5.19 |

**Guarded v4 delivered the most timely answers.** Slack gating cut first-token P95 by 42% versus guarded v4 but lost 52 timely answers. No policy met both 300 ms and 99%. The earlier five-seed regression exposed v3 skipping decodes. The last four columns cover eight fresh paired seeds at six parcel requests/s and average run-level P95s. [T4 results, CPU replay and accuracy](docs/slack_results.md) · [Paired intervals and p-values](experiments/slack_stats.json)

When short questions, long documents and reasoning requests compete for limited GPU memory, which scheduling decisions improve timely answers, and which users wait longer?

[Regression report](research/regression.pdf) · [Paper review](research/regression_review.md) · [Interactive decoder traces](experiments/decoder_view.html) · [Reproduce the analysis](docs/regression_reproduction.md)

[Earlier six-page research draft](research/headroom.pdf) · [Interactive simulation explorer](experiments/explorer.html) · [T4 follow-up](docs/paced_results.md) · [Simulation study](docs/mixed_results.md) · [Research scope](research/scheduling_scope.md)

## Findings

- **[Follow-up T4 trials](docs/ladder_gpu.md)** across five new parcel seeds gave table-based v4 474/480 timely responses versus 472 for guarded v4. Mean first-token P95 fell from 1,129 to 935 ms. Async v2 gained 52 timely answers over synchronous v2 with identical token sequences. No run met both targets.

- **V4 timing calibration.** On archived T4 traces, the new table reduced P95 timing underestimation from 25.5 to 12.5 ms but raised average absolute error. Across 368 CPU trials, none of the new settings achieved both targets at six requests/s. [Controller comparison and reproduction](docs/v4_ladder.md)

- **17 T4 transfer trials.** V4 met both targets on shared prefixes, gained five timely answers over v2 on 1.7B and missed the target under pressure. A simulated v4 recovery rule reached 254 ms and 99.74% on retrospective parcel replays, then missed both targets with 10% slower steps. [Hardware results](docs/v4_transfer.md) · [Latency research](docs/v4_tail.md)

- **Guarded v4 on a T4.** At six parcel requests/s, v4 met all deadlines for 763/768 requests versus 719/768 for v2. Mean timely throughput rose 5.5%, while mean first-token P95 rose from 264 to 648 ms. Neither policy gave a strictly correct answer. Keep v4 opt-in. [Full v4 findings](docs/v4_findings.md) · [Paired analysis](experiments/guarded_gpu.json) · [Trial data](experiments/guarded_gpu.csv)

- **Guarded v4 in CPU replay.** At six arrivals/s, v2, previous v4 and updated v4 averaged 4.59, 5.31 and 5.48 timely responses/s. Mean P95 first-token delays were 0.37, 1.51 and 1.55 seconds. At eight arrivals/s updated v4 trailed previous v4. These historical projections predate the hardware trial. [Results](docs/guarded_results.md) · [Test plan](docs/guarded_protocol.md)

- **What caused the 89/96 to 13/96 drop?** In 25 controlled T4 runs, a continuing prompt could spend v3's shared token budget before active answers got a turn. Moving those answers first eliminated 8,223 skips and improved timing from 145 to 386 passes out of 480. V2 had 377. The variant lost 47 short-question passes and gained 56 document passes versus v2. Keep decoder priority experimental. [Results](docs/regression_results.md) · [Reasoning and simulation checks](docs/transfer_checks.md)

- **T4 mixed traffic.** In five paired Qwen3-0.6B trials at 4 requests/s with a 960 MiB KV budget, Adaptive v2 passed 76/90 requests and v3 passed 75/90. Mean v3 minus v2 goodput was −0.010 answers/s (95% paired interval −0.107 to +0.066). Both passed 30/30 short and 17/30 reasoning requests. Every first token was timely.
- **Identical outputs, different delivery.** In a separate 96-request parcel pair at 6/s, v2 met all timing goals 89 times and v3 only 13. Every miss involved token generation pace alone. Neither produced a strictly formatted correct response. Keep v3 experimental.
- **Simulation.** In 1,200 independent-replication runs across six schedulers, v3 gained 4.7% mean timing goodput over v2. Its advantage over the Cascade adaptation was uncertain. The PASCAL adaptation had the shortest mean P95 first-answer delay and Nested WAIT discarded the least work. The simulator got the parcel ranking wrong.
- **Load limits.** Across five previously evaluated Azure windows, v3 and v2 both reached the 90% threshold through 0.25 requests/s at 192 blocks and 0.30 at 384. These short runs cannot establish sustained capacity.

[Earlier GPU campaign](docs/campaign.md) · [Deadline audit](docs/deadlines.md) · [Load protocol](docs/protocol.md) · [Historical corrections](docs/validation.md) · [Progress](experiments/progress.md)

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

To reproduce the [mixed results](docs/mixed_results.md), follow the CPU commands there. Use [the T4 report](docs/paced_results.md) for offline hardware analysis. To explore the replication by class, download `experiments/explorer.html` and open it locally.

## Implementation

Headroom generates workloads, exposes visible request state to policies, simulates batching and KV pressure, and measures deadlines. Its custom GPU scheduler changes ordering and admission inside vLLM. vLLM supplies model execution, allocation, kernels and token streaming. The simulator uses independent policy implementations. Its prefix model does not simulate real eviction. Oracle baselines have privileged length information.

See the [GPU pilot](docs/protocol.md), [artifact guide and interview questions](docs/interview.md) and [historical technical walkthrough](docs/technical_walkthrough.md). The original [experiment report](docs/experimental_report.md) and ledger retain legacy definitions.
