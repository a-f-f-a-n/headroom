# Research Comparison Matrix

Classification legend:
- **Faithful** = direct reproduction of the core algorithm
- **Adapted** = simplified single-GPU / simulator adaptation preserving core mechanism
- **Reference** = studied conceptually; not directly implemented due to hardware/cluster scope

| Paper / System | Venue / Date | Problem Addressed | Core Scheduling Mechanism | Memory / KV Strategy | Requires Future Lengths? | Hardware in Paper | Single-GPU Suitability | Headroom Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Orca | OSDI 2022 | Static batching head-of-line waste | Iteration-level continuous batching | Static/contiguous | No | Multi-GPU | High | Substrate (sim + vLLM) |
| vLLM (PagedAttention) | SOSP 2023 | KV fragmentation & low batching | FCFS + reactive preemption | Paged block KV, CoW prefix | No | Single/Multi-GPU | High | **Faithful** stock GPU baseline, **Adapted** simulator FCFS |
| Sarathi-Serve | OSDI 2024 | Prefill-induced decode stalls | Chunked prefill + stall-free hybrid batches | Paged KV | No | Single/Multi-GPU | High | **Adapted** (token-budget chunked prefill in sim) |
| DistServe / Splitwise | OSDI/ISCA 2024 | P/D interference | Disaggregated P and D pools | KV transfer across pools | No | Multi-GPU | Low (needs >=2 GPUs) | Reference |
| SGLang | NeurIPS 2024 | Redundant prefix recompute | RadixAttention cache-aware scheduling | Radix-tree LRU KV | No | Single/Multi-GPU | High | **Adapted** (prefix-reuse workload + cache-aware score) |
| Llumnix | OSDI 2024 | Cross-replica load imbalance | Live KV + request migration | Cross-GPU KV migration | No | Multi-GPU | Low | Reference |
| FastServe | NSDI 2026 (arXiv:2305.05920) | HoL blocking under heavy tails | Skip-Join MLFQ + starvation promotion | Proactive GPU-host KV swap | No (uses prompt prefill profile) | Single/Multi-GPU | High (recompute fallback) | **Adapted** (`skip_join_mlfq`, recompute instead of swap) |
| Fluid-Guided (WAIT / Nested WAIT) | arXiv:2504.11320 (v4 Jun 2026) | Eviction collapse from KV growth | Fluid-threshold admission + staged decode gating | Safety buffer prevents overflow | WAIT: Yes; Nested WAIT: No | Single A100 (Llama-2-7B) + Vidur | High | **Adapted** (`nested_wait` memory-threshold admission) |
| PASCAL | arXiv:2602.11530 (Feb 2026) | CoT reasoning inflates TTFAT | Dual-queue phase-aware (reasoning high, answering RR low, length demotion) + phase migration | Phase-sensitive preemption | No (observes `</think>`) | Multi-GPU (DeepSeek-R1-32B) | Medium-High (intra-instance part) | **Adapted** (`pascal_phase`, single-GPU dual-queue) |
| OServe | arXiv:2602.12151 (v2 May 2026) | Spatial-temporal heterogeneity | Two-level max-flow + deployment switching | Replica reconfiguration | Workload forecasting | Multi-GPU cluster | Low | Reference (informs shift workloads) |
| Cascade | arXiv:2608.06557 (v2 Nov 2026) | Heterogeneous SLO latency headroom | Continuous per-request latency budget scheduling | Budget-guided multi-tier KV prefetch/recompute | Estimated service time | GB300 NVL72 + Vidur | Medium-High (single-tier HBM) | **Adapted** (`cascade_budget` with uncertainty margin) |
| PackServe | arXiv:2609.33224 (Sep 2026) | Agentic KVC reuse + TPOT SLO packing | White-box P/D interference model + request packing | Locality-preserving routing | No | 64x H20 / 1000+ GPU cluster | Low (cluster); High (cost model) | Reference (white-box P/D cost model in sim) |
| Tetris (Spec. Decoding) | arXiv:2502.15197 (Feb 2025) | Wasted draft verification in SD | Optimal draft-token selection | Standard KV | No | GPU | Low (orthogonal: SD) | Reference |
| Productive Preemption | arXiv:2611.20106 (Nov 2026) | Thrashing from naive preemption victims | Cost-benefit victim selection | KV freed vs remaining work | Estimated | Single/Multi-GPU | High | **Adapted** (victim selection hook in sim) |
| cμ-Rule LLM | arXiv:2611.04807 (Nov 2026) | Memory-bottlenecked holding cost | Fluid-optimal cμ priority rule | Fixed KV bottleneck | Class stats | Single GPU + sim | High | Reference / future baseline |
| **Headroom Adaptive** | This project | Mixed interactive + reasoning under tight KV & SLOs | Memory headroom + latency budget + phase awareness + aging + anti-thrash preemption | Proactive admission buffer + smart victim | No (uses online estimator + uncertainty) | Single L4/T4 + sim | High | **Independent** (evaluated via ablations) |

## Explicit Distinction: Oracle vs. Realistic Policies

- **Oracle baselines** (marked `oracle=True` in code and charts): `srpt_oracle` and `sjf_oracle` access ground-truth `target_output_tokens`. They provide privileged references. Minimizing remaining work does not guarantee maximal deadline goodput.
- **Realistic policies** (`oracle=False`): Only observe `prompt_len`, elapsed time, generated tokens so far, phase transitions (`</think>`), prefix cache hit count, KV occupancy, and historical class statistics (online EWMA estimator).
