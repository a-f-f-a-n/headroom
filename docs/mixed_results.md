# What changes when three classes share the GPU?

The [offline explorer](../experiments/explorer.html) compares all six schedulers at each traffic and cache setting. Download the file and open it locally. All results on this page are simulations except the explicitly labeled T4 measurements. A compliant answer completes and meets all applicable deadlines. Correctness requires separate grading.

## Independent replication

The unit here is a **run**, with 30 arrivals and full drain. Rates and class fractions are averaged equally over 20 scenarios within each of ten new seeds. The lowest class score is calculated separately in each run before averaging. P95 values are means of run percentiles. All paper-inspired methods use local adaptations.

| Policy | Compliant/s | Short | Document | Reasoning | Lowest class | P95 first answer (s) | Pauses/run | Lost tokens/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FCFS | 0.731 | 77.7% | 68.7% | 76.7% | 61.6% | 16.22 | 29.74 | 12,421 |
| Nested WAIT | 0.713 | 72.9% | 67.4% | 70.5% | 56.7% | 14.53 | 0.98 | 945 |
| PASCAL | 0.745 | 85.8% | 65.3% | 87.3% | 60.5% | 13.04 | 10.74 | 11,313 |
| Cascade | 0.768 | 90.0% | 67.2% | 82.1% | 62.7% | 15.99 | 17.34 | 10,070 |
| Adaptive v2 | 0.740 | 76.5% | 68.4% | 76.7% | 59.8% | 14.52 | 2.86 | 3,586 |
| Adaptive v3 | 0.775 | 84.7% | 68.8% | 80.2% | 64.3% | 14.13 | 2.66 | 3,206 |

**Goodput.** V3 gained 0.0350 compliant answers/s over v2 (+4.7% relative to the mean), with a positive scenario-averaged difference in all ten seeds. A paired 95% percentile interval was [0.0251, 0.0459]. The exact two-sided sign-flip check gave p = 0.00195 under sign exchangeability. The difference against Cascade was 0.0073 [−0.0004, 0.0168]. These secondary comparisons are exploratory, with no multiplicity adjustment. PASCAL had the lowest average P95 first-token and first-answer times, while Nested WAIT discarded the least work.

**Memory.** At 64 blocks FCFS averaged 52.49 pauses and 22,323 lost tokens per run. At 192 it averaged 6.98 and 2,518. V3 averaged 5.09 and 6,067 at 64. Its goodput improvement over v2 was larger with the roomier cache (+0.0463 vs +0.0237). Lost tokens measure work discarded on eviction, including terminal evictions. The simulator fails a request after its 51st preemption. Failed requests stay in the denominator. The run files also count long initial waits, which miss stalls after admission.

**Fairness.** With 64 blocks, v3's mean lowest class score (49.2%) trailed FCFS (50.4%). With 192 it led 79.3% to 72.7%. Across both sizes, v3 improved this score by 4.46 percentage points over v2. Interactive gains were 8.19 points and reasoning gains 3.51. Document gains were 0.45 points with an interval spanning zero. Minority classes have just three samples per heavy trace. A class index can obscure the identity of the losing group. The raw tables include Jain's index over the three class success rates, with an empty value for all-zero rates.

[Replication runs](../experiments/replication.csv) · [Summary](../experiments/replication_summary.csv) · [Paired intervals](../experiments/replication_pairs.csv)

## Which mechanisms mattered?

The [initial comparison](../experiments/mixed.csv) found v2 minus phase-disabled v2 goodput of +0.00067 [−0.00050, 0.00165]. That switch affects interactive priority, reasoning protection and answer demotion together. In the [fresh follow-up](../experiments/mixed_follow.csv), removing **only** reasoning protection changed goodput by +0.00195 [−0.00061, 0.00451]. Neither contrast identified a reliable incremental advantage from that particular protection rule. PASCAL changes multiple decisions, so its performance cannot be attributed solely to phase information.

| Change from v2 on seeds 401–405 | Difference in compliant answers/s | 95% seed interval |
|---|---:|---:|
| Limit prompt work during generation | +0.0057 | −0.0049 to +0.0170 |
| Halve the reserve at low recent preemption pressure | +0.0096 | +0.0065 to +0.0128 |
| Combine both in v3 | +0.0254 | +0.0117 to +0.0443 |

The combined change helped on average but hurt at one request/s with 64 blocks on both balanced and changing traffic. The latter lost 16 percentage points of reasoning success. The small decline in overall document attainment on these seeds did not persist on the independent replication. Panels below use different seed sets. Compare within each panel.

![Class changes in percentage points](../experiments/mixed.png)

[Design and splits](mixed_protocol.md) · [Scenario means](../experiments/mixed_scenarios.csv) · [Five-seed intervals](../experiments/mixed_pairs.csv)

## Where simulation breaks down

Replacing the prefill coefficient by 65% of its initial value, as previously fitted on development lookups, kept the mixed v3 minus v2 goodput direction (+0.0272/s). Yet v3 now missed 60 token-speed deadlines against 55 for v2. A similar aggregate trend can arise from different mechanisms.

| Parcel requests/s | Measured v2 T4 passes | Simulated v2, original cost | Simulated v2, 65% cost |
|---|---:|---:|---:|
| 6 | 385/480 | 134/480 | 441/480 |
| 24 | 3/480 | 3/480 | 0/480 |

Replay supplies measured v2 arrival and output lengths. At six requests/s even the better of the two estimates missed by 56 answers. At 24 the original pass count matched while the number missing token speed differed (426 vs 453 measured). The model is inadequate for forecasting hardware deadline counts. The GPU and simulated scheduler implementations also differ.

[Sensitivity runs](../experiments/mixed_sensitivity.csv) · [Parcel replay](../experiments/parcel_replay.csv) · [Measured deadline breakdown](deadlines.md)

## Reproduction

Use the README development environment from the repository root. These commands use CPU only. The report and explorer consume the generated CSV files.

```bash
python -m benchmarks.analysis.deadlines
python -m benchmarks.simulation.mixed
python -m benchmarks.simulation.mixed --follow
python -m benchmarks.reports.mixed_report
python -m benchmarks.simulation.mixed_sensitivity
python -m benchmarks.simulation.replication
python -m benchmarks.plots.explorer
```

## Does the gain increase the Azure load limit?

The [Azure extension](../experiments/paced_limits.csv) uses the [earlier protocol](protocol.md), a separate workload with no reasoning labels. Across the same five evaluation windows, v3 and v2 both passed through 0.25 requests/s at 192 blocks and 0.30 at 384 blocks. At the smaller capacity and 0.30 requests/s, v3 passed 179 of 200 scored arrivals. FCFS met the threshold with 180. V3 did not raise this observed limit. These windows had already been inspected before designing v3. They provide an exploratory check and cannot prove stability. Run `python -m benchmarks.simulation.paced_sweep` to replay v3 and merge with the original sweep.
