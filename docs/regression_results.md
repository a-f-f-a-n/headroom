---
title: "Headroom | Why 89 became 13"
subtitle: "How a shared work limit delayed answers on one T4"
geometry: margin=0.92in
fontsize: 11pt
colorlinks: true
urlcolor: teal
---

## What went wrong?

When a model serves several people at once, it divides its time between reading new questions and writing answers already in progress. Headroom v3 tried to keep answers moving by limiting work per turn. **It counted space for each active answer, but the order of work let unfinished questions take that space.**

Imagine four people waiting for their next word and a long document still being read. The scheduler allows 104 tokens this turn. Reading 104 document tokens first leaves everyone waiting. Writing one token for each person first still leaves 100 tokens to read. The same limit allows either outcome.

### The original case

Both versions generated exactly the same token sequences for all 96 parcel questions. V2 delivered **89** within all timing targets. V3 delivered **13**. Both started and finished every response within the respective deadlines. All the misses came from slow average output after the first token. Neither version evicted work to recover memory.

The old log lacked individual scheduling decisions. We added a record of who was ready and who actually got a token. We then ran the original workload again with five settings and repeated the comparison on four new workloads.

| Setting | Original workload rerun /96 | Five runs /480 | Skipped turns |
|:--|--:|--:|--:|
| V2 | 78 | 377 | 0 |
| Change memory reserve only | 77 | 365 | 0 |
| Limit work only | 14 | 138 | 8,489 |
| V3 with both changes | 20 | 145 | 8,223 |
| V3 with active answers first | 81 | 386 | 0 |

The rerun reproduced the direction and mechanism with different absolute timing. All five settings generated identical output on this rerun. Across the five workloads, 478 of 480 requests had identical tokens under every setting. Restricting the analysis to them gave 376, 145 and 384 timely responses for v2, v3 and the reordered variant.

**Decision.** Keep v2 as the reference. Giving answers priority recovers much of the lost service, but short questions pay a price. The next comparison should protect those users explicitly.

\newpage

## How strong is the evidence?

We used Qwen3-0.6B on a Tesla T4 with 960 MiB for the key/value cache, synchronous scheduling and six arrivals per second. Each of five workload seeds ran in a randomized order of five settings, each in a fresh process. Another five trials varied the maximum number of active requests, and one served 18 mixed requests individually. The 31 verified trials contain **2,898 request executions**. The original pair stays separate.

![](../experiments/regression/comparison.png)

Each dot on the left represents one run. Diamonds show means. The right panel reuses the 32-request v3 run. The two timing targets can fail together.

### Which change mattered?

The prespecified comparison measured the effect of switching on the limit under each memory setting, then averaged the two differences per seed. The changes were −60.5, −43, −50.5, −22 and −53.5 timely answers per 96. The average was **−45.9** (paired 95% bootstrap interval −55.7 to −33.9), or −42.25 on the four new seeds. Changing the reserve averaged −0.5 (−2.7 to +1.7). The interaction was +3.8.

Moving active answers first recovered **48.2 per 96** over v3 (+39.0 to +56.2), including +45 on new seeds. With five paired seeds even five changes in the same direction yield a two-sided exact sign-flip p of 0.0625. The intervals summarize a small set of workloads. Requests sharing one queue are dependent.

### Did the shared budget actually run out?

V3 skipped 8,223 of 16,109 ready opportunities. Every omission coincided with a fully spent budget. Some answers missed 12 consecutive turns. Of the 398 affected requests, 63 passed. All 82 without skips passed. The median longest delivery gap was 307 ms versus 25 ms respectively. A scheduler turn and a delivered chunk are different events. The strongest evidence comes from changing the order and seeing omissions disappear across all five seeds. No preemptions occurred in the 25 main trials.

\newpage

## Who benefits from the change?

| Timing result | V2 | V3 | V3, answers first |
|:--|--:|--:|--:|
| Short questions on time /229 | 192 | 85 | 145 |
| Long documents on time /251 | 185 | 60 | 241 |
| Timely responses per second | 4.63 | 1.66 | 4.58 |
| First token, mean run P95 | 323 ms | 1,374 ms | 1,041 ms |
| Time per output token, mean run P95 | 85 ms | 137 ms | 57 ms |
| Streams with a gap above 4× target | 136 | 334 | 0 |

P95 is the point at which 95% of measurements are at or below that value. Throughput counts responses meeting all timing goals divided by elapsed time including the final drain, averaged across runs. Gap counts use client deliveries, which can combine tokens.

Compared with v2, the variant gained 56 long-document passes and lost 47 short passes. Both directions held on every seed. Among short questions, 50 went from passing to failing and three went the other way. The gain overall was just 1.8 per 96 (−4.4 to +7.4). The throughput change was −0.041/s (−0.299 to +0.200). There is no reliable overall win.

### Why did 94 answers still miss?

All missed average pace by at most 10 ms per token. Short questions allow 50 ms, documents 60 ms. Under decoder priority, 698 of 1,228 consecutive scheduler intervals with both prompt and answer work exceeded 50 ms. Zero of 1,097 answer-only intervals did. Their medians were 53 and 10 ms respectively. These observations include host work. They suggest testing a smaller prompt allowance when short requests are active. They cannot isolate GPU kernel time or attribute each miss to a particular interval.

Lowering concurrency alone shifted the problem. A single active request met every pace target and missed 44 first-token deadlines. Four active requests gave 64 passes, the highest of the six settings tested on this one workload. All generated tokens matched across the sweep.

### Did anyone get the right answer?

The parcel task required only six digits. **Zero** responses followed that rule correctly. An exploratory checker also accepted a specific affirmative sentence naming the correct parcel and tag. Each setting then scored 432/480, of which 340, 132 and 342 were timely for v2, v3 and decoder priority. This measures useful retrieval under a relaxed rule. The strict scores stand.

\newpage

## What else limits Headroom?

**Reasoning.** In the earlier mixed trials both versions passed 17/30 reasoning prompts. Every first generated token was timely, yet 13 visible answers per version were late or missing. Four ran out of tokens. Six prompts changed pass status, three each way. Four of those switches also changed the generated sequence.

Serving seed 511 one at a time gave 18/18 passes versus 17/18 in the archived concurrent v2 trial. On the one recovered question, the model generated the same 1,326 tokens. Its visible answer arrived in 12.20 seconds instead of 19.51, crossing the 18-second goal. Three other reasoning sequences changed. This is one example where competition could matter. The other seeds and truncated cases still need isolation tests.

**Simulation.** The simulator already put decoders first. On measured request lengths, changing the simulated order moved v3 from 84 to 16 passes. Reducing assumed prompt cost to 65% gave 96 and 94. Neither configuration explained both historical policies. Training on three seeds and testing on two, median-only prediction missed scheduler intervals by 19.83 ms on average. Prompt count and decoder count reduced that to 4.61 ms. Adding cache occupancy and mixed work reduced it to 3.57 ms (95th percentile error 16.34 ms). This required actual allocation decisions. Predicting those decisions remains a separate problem.

**Public workloads.** We ran 720 simulations using 600 Azure conversation records and 600 positive-length BurstGPT records. At 128 cache blocks, mean pauses per run fell from 122.8 to 10.1 on Azure and stayed at 2.7 on BurstGPT. The adjacent windows use normalized arrival rates and generic deadlines. They show why cache pressure deserves separate testing. They carry no ground truth about reasoning or correctness.

### Three tests before changing the default

1. Follow [Sarathi-Serve, §4.2](https://www.usenix.org/conference/osdi24/presentation/agrawal) on service order. Keep the diagnostic switch. Check eviction order and prompt waiting under tight memory. The [pinned vLLM loop](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L815-L856) explains why Headroom's ordering matters.
2. Following [SLOWeave](https://arxiv.org/abs/2609.07883), profile mixed steps by prompt size, decoder count and cache load. Reserve a measured error margin. Track first-token delay, average pace and longest gaps independently. [Decode-Latency Feedback Prefill](https://arxiv.org/abs/2609.38386) describes the clock limitations.
3. Compare against v2 and stock scheduling on unseen tasks and a second hardware setting. Prespecify a short-request guardrail and measure exact correct answers per second. Validate decisions and timing separately as suggested by [ROSS](https://arxiv.org/abs/2611.34978). Use [Virtual Token Counter](https://www.usenix.org/conference/osdi24/presentation/sheng) for client fairness once client identities are available.
