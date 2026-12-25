# Literature Review: LLM Inference Scheduling Under Memory and Latency Constraints

## Scope and Framing

Modern LLM serving is a **two-phase, semi-information-agnostic, memory-constrained online scheduling problem**:

1. **Prefill vs. decode asymmetry:** Prefill processes all prompt tokens in parallel (compute-bound, high throughput per FLOP, produces the first output token and initializes KV cache). Decode generates one token per iteration autoregressively (memory-bandwidth-bound, extends KV cache linearly with output length).
2. **Endogenous memory growth:** Unlike classic CPU jobs with fixed memory footprints, an admitted request allocates KV cache proportional to `prompt_len + generated_len`. Overcommitting causes preemption (recomputation or host swapping); undercommitting leaves GPU bandwidth idle.
3. **Unknown output lengths:** Prompt length is known at arrival, but generation length is unknown—and for reasoning models (e.g., Qwen3 thinking mode, DeepSeek-R1), output lengths span orders of magnitude and exhibit heavy tails.
4. **Asymmetric phase sensitivity:** In reasoning models, interrupting/delaying the internal reasoning phase stretches Time-to-First-Answer-Token (TTFAT), whereas answering tokens are primarily sensitive to steady Inter-Token Latency (ITL) / Time-per-Output-Token (TPOT) thresholds.

This review synthesizes foundational systems and recent 2025–2026 scheduling papers to ground Headroom's simulator, baselines, and adaptive scheduler design.

---

## Foundational Systems

### Orca (OSDI 2022)
- **Problem:** Static request-level batching forces short requests to wait for the longest request in the batch, wasting GPU cycles and inflating latency.
- **Core idea:** Iteration-level scheduling (continuous batching) and selective batching (splitting attention per request while batching linear layers).
- **Relevance to Headroom:** Every modern scheduler—including our discrete-event simulator and vLLM baseline—assumes iteration-level continuous batching as the substrate.

### vLLM & PagedAttention (SOSP 2023)
- **Problem:** Contiguous KV cache allocation wastes GPU memory via internal/external fragmentation and prevents sharing.
- **Core idea:** Block-paged KV cache with virtual-to-physical block tables, copy-on-write prefix sharing, and FCFS scheduling with recompute/swap preemption when blocks run out.
- **Limitations:** Default scheduling is FCFS (susceptible to head-of-line blocking under mixed/heavy-tailed workloads) and reactive preemption (only triggers after exhausting blocks).
- **Relevance to Headroom:** Unmodified vLLM serves as our real-GPU baseline.

### Sarathi-Serve (OSDI 2024)
- **Problem:** Colocating long prefills with active decodes causes generation stalls (decode ITL spikes); separating them sacrifices throughput.
- **Core idea:** **Chunked prefill** splits long prompts into fixed token budgets and packs them alongside active decode tokens into stall-free hybrid batches.
- **Relevance to Headroom:** Implemented as a batch-construction mechanism (`chunked_prefill_token_budget`) orthogonal to request ordering.

### DistServe (OSDI 2024) & Splitwise (ISCA 2024)
- **Problem:** Prefill-decode interference makes it hard to simultaneously satisfy tight TTFT and TPOT SLOs on colocated replicas.
- **Core idea:** Disaggregate prefill and decode onto separate GPU pools and transfer KV cache over high-bandwidth interconnects.
- **Suitability for single-GPU:** Not directly reproducible on a single Colab L4/T4 GPU (requires at least 2 GPUs and fast interconnect). Informs our analysis of P/D interference in colocated scheduling.

### SGLang (NeurIPS 2024)
- **Problem:** Multi-turn chat, few-shot, and agentic workloads recompute shared prefixes across requests.
- **Core idea:** RadixAttention (radix-tree LRU KV cache) for automatic prefix reuse and cache-aware request scheduling.
- **Relevance to Headroom:** Modeled via shared-prefix workloads and prefix-cache-aware scoring in our simulator and benchmark suite.

### Llumnix (OSDI 2024)
- **Problem:** Dynamic load imbalance, fragmentation, and changing request lengths across multiple model replicas.
- **Core idea:** Live request and KV cache migration across instances with near-zero downtime.
- **Suitability for single-GPU:** Multi-instance system; outside single-GPU scope, documented for completeness.

---

## Recent Research (2025–2026)

### FastServe (NSDI 2026; arXiv:2305.05920)
- **Problem:** Non-preemptive FCFS causes head-of-line blocking for short requests under heavy-tailed output lengths.
- **Algorithm:** **Skip-Join Multi-Level Feedback Queue (MLFQ)**. Uses the known prompt length (profiled first-iteration time `t_init`) to place each arriving request directly into the highest-priority queue `Q_i` whose quantum `q_i >= t_init`, skipping upper queues. Unfinished requests are demoted as they consume quanta; periodic promotion prevents starvation of long requests.
- **Memory handling:** Proactively swaps KV caches between GPU and host memory.
- **Single-GPU adaptation in Headroom:** We implement **Skip-Join MLFQ with starvation promotion** as a simplified adaptation in our simulator (using recomputation cost instead of asynchronous host-GPU PCIe swapping when GPU KV blocks are exhausted).

### Fluid-Guided Online Scheduling with Memory Constraints (arXiv:2504.11320, v4 June 2026)
- **Problem:** Endogenous KV cache growth causes memory overflow and costly evictions, collapsing throughput in near-overloaded/overloaded regimes.
- **Mathematical foundations:** Formulates LLM inference as a multi-stage online scheduling problem with linear iteration times and GPU-resident KV constraints. Derives a fluid dynamics approximation to characterize the equilibrium batch composition, optimal throughput, and steady-state memory `M*`.
- **Algorithms:**
  - **WAIT (Waiting for Accumulated Inference Threshold):** Threshold-based admission control for known output lengths.
  - **Nested WAIT:** Extends WAIT to unknown output lengths by regulating advancement across decode-stage segments with a moderate safety buffer to hedge against overflow-induced evictions.
- **Single-GPU adaptation in Headroom:** Excellent fit for single-GPU study. We implement a simplified **Nested-WAIT-inspired memory-headroom admission controller** that gates new admissions and stage advancement against KV occupancy thresholds rather than running blind until eviction.

### Online Scheduling for LLM Inference with KV Cache Constraints (arXiv:2502.07115, v5 Jan 2026)
- **Problem:** Theoretical competitive analysis of online admission and eviction when KV cache capacity is the binding constraint and output lengths are unknown.
- **Relevance to Headroom:** Reinforces our distinction between memory-feasibility admission control and pure request-ordering policies.

### PASCAL (arXiv:2602.11530, Feb 2026)
- **Problem:** Reasoning-based LLMs (CoT models) emit long internal reasoning traces before the first user-visible answer token. Conventional single-phase schedulers ignore the asymmetric interruption sensitivity of reasoning vs. answering phases.
- **Algorithm:** Hierarchical scheduler with two intra-instance queues:
  - **High-priority queue:** Reasoning-phase requests (minimizes blocking/preemption to protect TTFAT; in the paper, reasoning requests exceeding 5,000 tokens are demoted to prevent monopolization).
  - **Low-priority queue:** Answering-phase requests (time-shared round-robin with token quantum of 500 to maintain answering-phase TPOT/QoE threshold `>= 0.95`).
  - At the reasoning-to-answering transition (`</think>`), the instance-level scheduler can migrate requests across replicas.
- **Reported results:** On DeepSeek-R1-Distill-Qwen-32B, reduces tail TTFT (defined as time to first answer token) by up to 61% on AlpacaEval2.0 and 72% on Arena-Hard vs. FCFS, and 29–33% vs. RR.
- **Single-GPU adaptation in Headroom:** Multi-instance migration at `</think>` cannot run on one GPU, so we faithfully adapt the **intra-instance dual-queue phase-aware scheduler** (with reasoning-length demotion cap and round-robin quantum within queues) and evaluate it on Qwen3 thinking workloads.

### OServe (arXiv:2602.12151, v2 May 2026)
- **Problem:** Spatial heterogeneity (mixed request compute/memory profiles) and temporal heterogeneity (workload composition shifts over time) degrade static homogeneous cluster deployments.
- **Algorithm:** Two-level orchestration: lower-level max-flow workload assignment across heterogeneous replicas, upper-level flow-guided model deployment switching.
- **Suitability for single-GPU:** Primarily a multi-GPU cluster orchestration paper. Informs our temporal workload shift experiments (testing whether Headroom adapts when interactive vs. reasoning mix changes over time).

### Cascade (arXiv:2608.06557, v2 Nov 2026)
- **Problem:** Requests sharing the same SLO target differ by orders of magnitude in prompt length, output length, execution cost, and prefix KV reuse, leaving vastly different **latency headroom**.
- **Core abstraction:** **Per-request latency budget** = `SLO - predicted_remaining_service_time`, continuously updated as the request waits, executes, and experiences contention.
- **Mechanism:** Uses the single budget to jointly coordinate request scheduling (prioritizing low-remaining-budget requests while keeping fairness across length classes) and prefix KV-cache movement across memory tiers (prefetch/restore vs. recompute).
- **Reported results:** On production traces across three LLMs, reports 2.4x–10.4x goodput gains and 40–76% lower SLO violations vs. vLLM FCFS (depending on version/benchmark regime), while preserving fairness.
- **Single-GPU adaptation in Headroom:** Multi-tier HBM/DRAM/SSD prefetching is simplified to a single-GPU HBM + recomputation model, while we directly implement the **continuous per-request latency-budget scheduler** (without future oracle lengths, using a configurable length estimator + uncertainty margin).

### PackServe (arXiv:2609.33224, Sep 2026)
- **Problem:** Agentic workloads share long prefixes (~80% cached tokens in production traces) and have tight TPOT SLOs. Naive consolidation breaks KVC locality or causes P/D interference.
- **Algorithm:** Gateway-level scheduler using compact white-box latency models of P/D interference to pack requests onto fewer serving instances while preserving KVC reuse and TPOT headroom.
- **Reported results:** 13.0–24.6% fewer active GPU-hours on 64 H20 GPUs and 34.7% fewer instances in a 1000+ GPU production cluster.
- **Suitability for single-GPU:** Cluster-level packing across replicas is out of scope; its **white-box linear P/D interference latency model** directly informs Headroom's simulator calibration and batch token-budget admission.

### Tetris (Speculative Decoding: arXiv:2502.15197) & Related Naming
- Note: Several papers use the name "Tetris" in serving contexts:
  - *Tetris: Optimal Draft Token Selection for Batch Speculative Decoding* (arXiv:2502.15197) — selects optimal draft tokens across requests to maximize batch verification throughput.
  - *Tetris: Efficient and Predictive KV Cache Offloading* (cited in late-2026 preemption work such as arXiv:2611.20106) — predictive KV cache offloading for agentic/reasoning workloads.
- **Relevance to Headroom:** Highlights the memory-vs-recompute tradeoff in preemption victim selection (see arXiv:2611.20106, *Making Preemption Productive in Long-Output LLM Serving*): victim choice must balance immediate KV freed against wasted progress/remaining decode work.

### Additional 2026 Papers Identified
- **Asymptotic Optimality of cμ-Rule for LLM Inference Scheduling (arXiv:2611.04807):** Shows a cμ-inspired priority rule minimizes holding cost and maximizes full-run throughput under KV-memory bottlenecks in a calibrated fluid limit.
- **Agentix (NSDI 2026):** Program-level attained-service scheduling (PLAS/ATLAS) for multi-call agentic DAGs.
- **RuleForge (arXiv:2612.20271):** Learns compact arithmetic priority rules over request features via simulator verification.

---

## Key Open Questions for Single-GPU Investigation

1. **Non-clairvoyant reasoning bursts:** On a single memory-constrained GPU (L4/T4), how much does PASCAL's reasoning-first rule help TTFAT vs. hurting interactive short-request SLOs when reasoning and interactive traffic are mixed?
2. **Headroom-based admission vs. reactive preemption:** Does a Nested-WAIT-style memory headroom buffer meaningfully cut recomputation overhead without starving bursty arrivals?
3. **Budget uncertainty:** How sensitive is Cascade-style latency-budget scheduling to output-length prediction error (e.g., mean vs. conservative P80 vs. oracle)?
4. **Preemption victim selection:** Under KV exhaustion, does evicting the largest-KV request, newest request (vLLM default LIFO), or lowest-progress/longest-remaining-estimate request yield better SLO-compliant goodput?
5. **Simulator fidelity:** How closely does a calibrated linear-iteration-time discrete-event simulator match real `vLLM` execution on Qwen3-0.6B / Qwen3-1.7B on Colab L4?
