---
title: "Headroom | Guarded v4 update"
subtitle: "CPU replay of T4 workloads · Hardware validation pending"
geometry: margin=0.85in
fontsize: 11pt
---

## What changed

The policy still runs as `guarded_v4`. It continues to give active answers the first turn and keeps v2's memory reserve. Two changes govern how much prompt reading can share the turn.

**Learn the timing margin.** Compare actual scheduler intervals with predictions for the work granted. After eight eligible observations, use the 75th percentile of the last 32 prediction errors, bounded between 2 and 8 ms. Start at 4 ms and reset after a gap above one second. Learn only from mixed steps where every active decoder got service and at least one continued.

**Check waiting deadlines.** Estimate how many turns each prompt will need, including work ahead of it. Compare normal chunks with chunks up to 32 tokens larger. Allow extra work if the forecast saves a turn and the normal estimate consumes at least half the remaining first-token time. Check the entire proposed step against every active stream's earned time. Commit one turn and reassess. The forecast assumes steady batch size and repeated chunks. Future arrivals and changes to the batch can invalidate it.

## Six requests per second

| Average per 96 requests | V2 | Previous v4 | Updated v4 |
|:--|--:|--:|--:|
| Timely answers per second | 4.586 | 5.313 | **5.482** |
| All timing goals met | 74.63 | 91.27 | **94.53** |
| Short questions on time | 37.53 | 40.20 | **43.40** |
| Documents on time | 37.10 | 51.07 | **51.13** |
| Mean P95 first-token delay | **0.37 s** | 1.51 s | 1.55 s |

The updated policy gained 3.2% in timely throughput over the previous v4 and 19.5% over v2. Across 2,880 executions per policy, average streaming pace misses fell from 140 to 43 versus the previous v4. One document missed its first-token deadline. Short questions accounted for 36 of the 43 pace misses.

**The main tradeoff remains slower starts.** P95 measures the point at which 95% of requests have started. We average this value across runs. Timely throughput counts complete answers meeting all timing targets divided by elapsed time including the final drain. These simulations replay recorded lengths. They do not evaluate answer correctness.

\newpage

## How sensitive is the result?

When every step took 10% longer, timely throughput rose from 3.50 for the previous v4 to 3.91 for the update. Missed first-token deadlines fell from 434 to 424, including 423 documents in the updated run. Missed streaming targets fell from 548 to 292. A request can miss both targets. With steps 10% faster, the change in timely throughput was small, from 5.81 to 5.84.

The load sweep holds the lengths fixed and changes the spacing of arrivals. It uses one timing draw per workload, including the first draw of the main study at six arrivals/s.

| Arrivals/s | V2 timely/s | Previous v4 | Updated v4 | Updated P95 start |
|--:|--:|--:|--:|--:|
| 4 | 3.98 | 3.99 | 3.99 | 0.35 s |
| 5 | 4.73 | 4.84 | 4.89 | 0.68 s |
| 6 | 4.58 | 5.29 | 5.53 | 1.45 s |
| 7 | 2.59 | 5.10 | 5.11 | 2.56 s |
| 8 | 1.17 | 4.81 | 4.72 | 3.44 s |

At eight arrivals/s the previous v4 was faster. At seven, the update missed 104 first-token deadlines versus 95 previously. These workloads cannot establish sustained capacity.

## Recovery from a burst

We shuffled each workload and scheduled three groups of 32 requests at 4, 8 and 4 arrivals/s. After the burst ended, work that arrived before the end of the burst took 2.49 seconds on average to finish under updated v4, 2.53 under previous v4 and 1.64 under v2. They delivered 94.5, 91.3 and 65.2 timely answers per 96 respectively. This measures clearance of earlier work while new requests continue arriving.

## Evidence limits

Previous v4 is commit 90532d8. The main 270 simulations use ten archived workloads with three policies, three timing scales and three draws. Samples come from T4 observations on three of the ten workloads. We examined multiple margin and forecast choices on these same workloads. Results are exploratory. We retained the sustained-chunk forecast for its results at six arrivals/s and under slower steps. No updated v4 run here preempted work. The model approximates native admission and timing. A fresh paired T4 comparison and separate cache-pressure tests remain necessary.
