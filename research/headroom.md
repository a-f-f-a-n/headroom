---
title: "Headroom"
subtitle: "When faster starts fail to deliver timely answers"
date: "Empirical systems study · Research draft"
geometry: margin=0.9in
fontsize: 11pt
colorlinks: true
linkcolor: teal
urlcolor: teal
---

## Abstract

An inference server can start more answers on time while still missing most service targets. We study short questions, long prompts and reasoning requests sharing one GPU. In archived T4 retrieval experiments at 24 arrivals/s, changing from stock vLLM to Adaptive v2 increased timely starts from 134 to 259 of 480. Only three v2 answers met every timing target. We decomposed the misses and evaluated Adaptive v3, which limits prompt work during generation and reduces its memory reserve when interruptions are rare. Across ten independent simulation seeds, it served 4.7% more compliant answers per second than v2. The relative benefits varied by workload class and memory pressure. Hardware measurements and replay error bound the conclusions that can be drawn from simulation.

## 1. What should a scheduler optimize?

When a server reads a long document, users already receiving answers can experience pauses. Delaying the document instead increases the time its owner waits. The decision becomes harder when the server holds several unfinished reasoning requests whose key-value (KV) cache grows with every token. If the cache fills, the server may evict state and later reconstruct it.

We ask how scheduling decisions affect throughput under deadlines, long waits, lost work and service across request classes. Three questions motivate the experiments. How often do timely starts survive the remaining deadlines? What does reasoning protection add to an existing scheduler? Can limits on prompt work and a flexible reserve improve completed-answer service under different memory conditions?

### Related work

[Sarathi-Serve](https://arxiv.org/abs/2403.02310) motivates chunked prompt processing. [Nested WAIT](https://arxiv.org/abs/2504.11320) regulates admission and progress under growing KV demand. [PASCAL](https://arxiv.org/abs/2602.11530) separates reasoning from answering, while [Cascade](https://arxiv.org/abs/2608.06557) coordinates service using remaining latency budgets. Headroom adapts individual ideas to a single GPU. It omits migration, multi-tier retrieval and the full nested stage model. [Virtual Token Counter](https://www.usenix.org/conference/osdi24/presentation/sheng) studies fairness between clients. Our question concerns differences in deadline success between types of work. These definitions can rank the same service differently.

\newpage

## 2. Experimental design

### What counts as a successful answer?

We measure time to first generated token (TTFT), time to first visible answer token (TTFAT), mean time per subsequent output token (TPOT) and total latency, from intended arrival where applicable. A reasoning token or a closing delimiter cannot start an answer. Generation must finish normally and contain a visible answer. We apply TPOT when output length exceeds one. Timing goodput divides completed answers meeting all applicable deadlines by elapsed seconds through the last completion. Accuracy requires separate scoring.

| Workload | First token | Visible answer | Per token | Total |
|:--|--:|--:|--:|--:|
| Short | 0.6 s | 0.6 s | 50 ms | 4.5 s |
| Long document | 2.0 s | 2.0 s | 60 ms | 22 s |
| Reasoning | 1.5 s | 18 s | 60 ms | 28 s |

These are synthetic deadlines. The T4 runner allows 5 seconds total for short questions and 2.5 seconds for both first-token measures on documents. We compare policies within each setting. Class success divides passes by all arrivals of that class. We average each run's lowest class success rate and also record Jain's index, undefined when all rates are zero.

### Policies and controls

All simulated policies see arrivals and observed progress. They receive no future output lengths. V2 prioritizes aging requests, considers estimated remaining time and protects early reasoning from eviction. It estimates service rates from previous steps and increases its reserve with cache use and recent preemptions.

V3 adds two rules. It halves the reserve below a recent preemption pressure of 0.1. With active decodes, it subtracts estimated decode time from the tightest per-token target and multiplies the remaining time by estimated prompt tokens per second. It rounds down with a one-token floor. The simulator allocates decode slots first. The vLLM 0.35.0 adapter temporarily caps total scheduled tokens at this budget plus the live decoder count. Native running order can consume those slots differently.

Each simulated trace has 30 requests. We cross five mixes (equal, 80% of each class, changing dominance), two exponential arrival rates (1 and 4/s) and two KV capacities (64 and 192 blocks of 64 tokens). Seeded traces share gaps and per-class length streams across policies. The simulator uses a T4-calibrated Qwen3-0.6B timing model. Its clock excludes scheduler CPU overhead. The independent replication resamples ten seed averages over the full grid 20,000 times. Intervals describe variation across these seeds.

\newpage

## 3. Results from simulation

### How much did phase information add?

In the first 600 runs, enabling v2's phase package changed goodput by +0.00067 answers/s (95% paired interval −0.00050 to +0.00165). This package also changes interactive priority and answer demotion. On five fresh seeds, removing only reasoning priority and victim protection changed goodput by +0.00195 (−0.00061 to +0.00451). These comparisons leave the benefit of that specific rule uncertain.

The second set of 600 runs tested the two v3 changes. Relative to v2, pacing alone added 0.0057 compliant answers/s, reserve adjustment alone added 0.0096 and the combination added 0.0254. The interval for pacing alone crossed zero. The combination hurt reasoning success by 16 percentage points in changing traffic at 1/s and 64 blocks.

### Can a separate sample reproduce the result?

![](../experiments/replication.png)

Each dot averages ten scenarios at a fixed capacity for one seed. Diamonds show means across seeds. The ten new seeds produced 1,200 runs across six policies. Adaptive v3 averaged 0.775 compliant answers/s against 0.740 for v2. The paired difference was +0.035 (95% interval +0.025 to +0.046). Every seed favored v3 on average. The two-sided sign-flip sensitivity check gave p = 0.00195 under exchangeability. The lead over Cascade was smaller (+0.0073, interval −0.0004 to +0.0168).

V3 improved short and reasoning attainment by 8.19 and 3.51 percentage points over v2. The document change was only +0.45 points (−0.63 to +1.46). Under tighter memory, FCFS scored higher on the lowest class (50.4% vs 49.2%) while discarding 22,323 tokens per run against 6,067 for v3. PASCAL had the lowest mean P95 first-answer time (13.04 s). Nested WAIT discarded the least work overall (945 tokens/run). Secondary comparisons are descriptive.

\newpage

## 4. Hardware evidence and model error

### Which check erased the first-token gain?

On a T4 with Qwen3-0.6B and 960 MiB available for KV state, the original five paired parcel trials at 24 arrivals/s yielded the following counts. The first two columns split timely starts by input length. The third counts complete answers failing only the average generation-speed requirement.

| Policy | Short starts | Long starts | Only TPOT failed | All passed |
|:--|--:|--:|--:|--:|
| Stock vLLM | 46/255 | 88/225 | 134 | 0/480 |
| Adaptive v2 | 179/255 | 80/225 | 256 | 3/480 |

All three v2 timing passes were long lookups. None passed strict exact-answer grading. At six arrivals/s, both policies missed only TPOT on 94 requests each. Stock passed 386/480 timing checks and v2 passed 385/480. Both retrieved the correct value in 420 cases under relaxed grading. The six-digit-only format proved restrictive. Delivery timestamps cannot attribute pauses to kernels, batching or streaming overhead individually.

### How far can the model be trusted?

On the six-arrivals/s v2 replay, the simulator predicted 134 passes using the original prefill cost and 441 after scaling that cost to 65% using separate development data. Even with measured output lengths supplied, both missed the observed 385. A similar direction of simulated goodput gain under both costs cannot substitute for a hardware comparison.

Five previously inspected Azure conversation windows provided a separate check. V3 and v2 met the 90% target with bounded observed queue growth through 0.25 requests/s at 192 blocks and 0.30 at 384. V3 missed the smaller-cache cutoff at 0.30 by one request in 200. The public trace lacks reasoning labels. Short windows cannot establish sustained capacity.

\newpage

## 5. A hardware reversal with identical answers

We fixed both versions before testing a fresh 96-request parcel trace at six arrivals per second (seed 510). Both T4 runs generated the same 1,676 output tokens with identical sequences for every request. All requests started and finished within their respective deadlines. Neither scheduler preempted a request. **V2 met every timing target on 89 requests and v3 on 13.** Every miss came from generation pace. Neither policy returned an exact six-digit-only answer.

![](../experiments/parcel_probe.png)

The upper panel shows active requests at scheduler steps including warmup. Each point below is one request positioned by intended arrival after warmup. A point above 100% missed its per-token target.

The median active count across scheduler steps rose from 3 to 10. V3 hit its reduced token limit on 326 of 492 steps. Mean time per output token at the 95th percentile rose from 64 to 145 ms. Fewer requests met the target in both classes (42 to 7 of 44 short and 47 to 6 of 52 long). Excessive preemption and differences in answer length cannot explain this pair. The step counts include warmup and do not measure time-weighted occupancy.

The simulation with these measured lengths predicted 16 v2 passes and 84 v3 passes. With the alternative prompt cost it predicted 94 and 96. Neither setting reproduced the direction. This single paired observation is a counterexample to assuming simulation transfers across workloads. Run order, kernel behavior, admission and native batch order remain potential contributors. The results do not identify a single causal mechanism.

\newpage

## 6. Three classes on a T4

We tested five paired seeds of 18 requests at four arrivals/s with a 960 MiB KV budget. Each trace contained six short table lookups, six long table lookups and six arithmetic problems with thinking enabled. All tasks requested a six-digit answer. Runs used greedy generation, 256 lookup tokens and 2,048 reasoning tokens. We shuffled policy order within each pair, maintained target arrivals and included all requests through drain. The two sessions used identical scheduler and workload code. Each pair ran within a single session.

| Outcome across five pairs | Adaptive v2 | Adaptive v3 |
|:--|--:|--:|
| Completed visible answers | 86/90 | 86/90 |
| All deadlines, short | 30/30 | 30/30 |
| All deadlines, document | 29/30 | 28/30 |
| All deadlines, reasoning | 17/30 | 17/30 |
| All deadlines, combined | 76/90 | 75/90 |
| Exact and timely | 43/90 | 44/90 |
| Mean compliant answers/s | 0.511 | 0.501 |
| Mean exact compliant answers/s | 0.284 | 0.291 |

The primary paired difference in timing goodput was −0.010 answers/s (95% seed bootstrap interval −0.107 to +0.066). Requiring an exact visible answer gave +0.007 (−0.012 to +0.033). Neither result supports a reliable advantage. Across 90 matched inputs, 16 generated sequences differed. V2 generated 36,972 tokens and v3 generated 36,434. Four reasoning streams per policy reached the generation limit. No preemptions occurred.

Every reasoning request generated its first token on time. For each policy, eight completed answers missed only the 18-second visible-answer target. One completed answer also missed the overall deadline, and four unfinished answers missed both. A timely first token therefore masked every reasoning miss. The short class passed all deadlines even though both schedulers missed 13 of 30 reasoning requests.

## 7. Conclusion and limitations

Keep v3 experimental. Its simulated goodput gain replicated across fresh seeds but did not transfer reliably to the T4. The largest matched hardware regression occurred with identical outputs. The next controlled test should isolate the token cap from the reserve and log per-request decode service gaps. Five short pairs on a small model cannot establish production capacity, hardware generality or fairness between tenants. The distinct tasks, deadlines and memory budgets also preclude pooling hardware and simulated results.

Reproduction materials include the fixed protocols, paired seed tables, raw trial archives and analysis commands in the Headroom repository under `docs/mixed_results.md` and `docs/paced_results.md`.
