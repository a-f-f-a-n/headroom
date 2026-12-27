---
title: "Headroom | Can v4 improve on v2?"
subtitle: "CPU replay of T4 workloads · Hardware validation pending"
geometry: margin=0.85in
fontsize: 11pt
---

## The candidate

**Guarded v4** gives ongoing answers the first turn. It then estimates how much prompt reading fits into the time left. An answer running ahead of schedule can share a little of its spare time. An answer falling behind reduces the next prompt chunk. The tightest active answer sets the limit. V2's cache reserve stays in place.

## Results at six arrivals per second

The values below are simulation averages over ten workloads with three timing draws each. A timely answer meets all original timing targets. This replay cannot measure correctness.

| Per run | V2 | V3, decoders first¹ | Guarded v4 |
|:--|--:|--:|--:|
| Timely answers per second | 4.586 | 4.622 | 5.313 |
| Timely answers out of 96 | 74.63 | 78.00 | 91.27 |
| Timely short questions | 37.53 | 29.10 | 40.20 |
| Timely documents | 37.10 | 48.90 | 51.07 |
| P95 first token, seconds | 0.37 | 1.16 | 1.51 |

¹ The middle column is the previous v3 pacing and elastic reserve with active answers first. P95 is computed within each run and then averaged.

**V4 gained 15.8% in simulated timely throughput.** It beat v2 on mean throughput for each of the ten workloads. It lost 0.67 short passes on seed 714. The aggregate class gains do not guarantee every workload benefits.

**The cost is slower starts.** At nominal speed, v4 missed two first-token deadlines across 2,880 executions and v2 missed zero. With step durations increased 10%, v4 missed 434 and v2 missed 26. Mean timely throughput at that speed was 3.50 versus 2.82 per second. When steps were 10% faster, it was 5.81 versus 5.52.

**Confidence limit.** The simulator predicted 74.63 passes for v2 against 76.20 measured on average, but missed individual workload averages by up to 16.33 passes. There is no measured v4 result. Keep v2 as the reference.

\newpage

## Where the tradeoff appears

The exploratory load sweep kept the questions and answer lengths fixed and changed the spacing of arrivals. These are ten workloads per rate and policy with one timing draw each. The six-per-second row reuses the first draw from the preceding table.

| Arrivals/s | Timely/s v2 | Timely/s v4 | P95 start v2 (s) | P95 start v4 (s) |
|--:|--:|--:|--:|--:|
| 4 | 3.98 | 3.99 | 0.24 | 0.32 |
| 5 | 4.73 | 4.84 | 0.26 | 0.62 |
| 6 | 4.58 | 5.29 | 0.38 | 1.61 |
| 7 | 2.59 | 5.10 | 0.82 | 2.62 |
| 8 | 1.17 | 4.81 | 1.69 | 3.32 |

At four arrivals/s v2 already passes nearly everything. At eight, v4 averages 19.6 late starts per 96. The heavier loads extend beyond the calibration rate. These short inputs cannot establish sustainable capacity.

## How the comparison works

The 270 main replays use the recorded v2 arrivals and output lengths on seeds 510, 711–714 and 201–205. Only the simulator knows the output lengths. The same simulator handles memory and admission for each variant. The replay samples one of 12 nearby measured scheduler intervals by step type, prompt tokens, decoder count and approximate cache occupancy. Timing samples come from 510, 711 and 712. It adjusts for prompt size at 0.19 ms/token. Samples omit many effects of worker execution, queue order and correlations between consecutive slow steps. The boundary workloads are separate from the fit. Three timing draws do not create three independent workloads.

The controller estimates mixed-step time from the earlier T4 regression fit. It adds a quarter of each stream's earned time margin to its 50 or 60 ms target, bounded between a 12 ms reduction and a 30 ms increase. It leaves a 4 ms margin for timing errors, allows at least 64 prompt tokens when capacity permits and respects the native ceiling. These are engineering choices for synchronous Qwen3-0.6B on a T4. The controller knows request classes via the benchmark ID prefixes. Client delivery can differ from scheduler time.

## Before making a hardware claim

The registered test pairs v2 and v4 on eight fresh seeds with 960 MiB cache. A win requires a positive lower 95% paired bootstrap bound on timely throughput, no aggregate losses on either class or strict correctness, complete responses and no skipped v4 decoder turns. A passing result still needs separate mixed-traffic testing. See the repository's guarded protocol and reproduction guide.
