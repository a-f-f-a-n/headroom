# Which scheduling claims can Headroom test?

This targeted review maps published mechanisms to the specific comparisons in the mixed study. It covers selected papers and their public abstracts. It cannot establish priority or exhaust all concurrent work.

| Source | Relevant mechanism | Scope of the Headroom comparison |
|---|---|---|
| [Sarathi-Serve](https://arxiv.org/abs/2403.02310) | Split large prompt reads into chunks that can share batches with generation | All six simulated schedulers share a decode-first planner. V3 limits aggregate prompt work as estimated token latency changes. A gain over v2 says nothing about a full Sarathi-Serve deployment. |
| [Fluid-guided scheduling](https://arxiv.org/abs/2504.11320) | Nested WAIT gates progression with unknown output lengths | Our implementation checks prompt admission, an estimated growth cushion and occupancy-dependent reserve. It omits the full nested stage model. Its results cannot test the paper's asymptotic guarantees. |
| [PASCAL](https://arxiv.org/abs/2602.11530) | Separate reasoning and visible answering, allow phase migration | Our single-device priority and victim rules omit placement and migration. A phase-disabled v2 comparison tests v2's particular scoring choices. Removing only reasoning protection preserves its interactive bonus and answer demotion. |
| [Cascade](https://arxiv.org/abs/2608.06557) | Allocate remaining latency across execution and multi-tier KV retrieval | Our budget score has a single memory tier. V3's step budget concerns token spacing, a different time scale from end-to-end slack. |
| [PackServe](https://arxiv.org/abs/2609.33224) | Model interference while packing requests across instances | V3 uses recent service estimates on a single instance. The study cannot measure routing efficiency or cluster cost. |
| [Stint](https://arxiv.org/abs/2611.20106) | Snapshot state, bound waiting and protect fresh decode progress on readmission | Headroom counts simulated discarded work and preemptions. It does not implement Stint's snapshots or evaluate its stated bounds. |
| [Virtual Token Counter, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/sheng) | Account for service to competing clients using token costs | Here the unit of fairness is a workload class's probability of meeting its own timing targets. Equal pass rates can coexist with unequal token service. No tenant-level fairness guarantee follows. |

## What would distinguish the study?

The empirical question is whether a gain in timely starts survives completion, generation-speed and class checks on the same workload. The matched comparisons, raw deadlines and controlled component removals are the evidence. Neither phase awareness, chunking nor keeping a memory reserve is a new idea. A stronger algorithm claim would require comparisons with complete implementations at the same hardware and quality settings.

For the initial map see [comparison matrix](comparison_matrix.md). For the implemented controls see [mixed protocol](../docs/mixed_protocol.md) and [T4 protocol](../docs/paced_protocol.md).
