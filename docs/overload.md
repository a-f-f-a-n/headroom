# When does Headroom improve timely goodput?

## Plan fixed before execution

Use a T4 with Qwen3-0.6B FP16, a 960 MiB KV cache, pinned vLLM 0.35.0 and Transformers 5.25.1. Compare native async FCFS, original async v4 and the deadline-aware v4 configuration selected from [short trials](t4_phase_results.md). Both v4 arms retain the hard admission guard. Shuffle the initial order and rotate positions. Compare within a seed on one assignment, using fresh processes.

- Primary comparison at 6 requests/s. Use three fresh seeds 1901–1903. Each runs 72 seconds each at 4, 5 and 6 requests/s, separated by 9 seconds. Flag spillover. Report paired seed differences with exact bootstrap intervals and two-sided sign flips.
- Secondary stress test at 10 requests/s with 192 requests. Replay 24 [Azure and BurstGPT lengths](../configs/transfer.md) each at a nominal 2 requests/s with the same scaled timestamps. Each secondary test uses one seed. The traces force token counts, so measure timing only and report forced length stops separately.
- Primary metric is completed answers meeting all class deadlines per second including drain. Track parsed correct goodput, token sequence differences, class attainment, per-class tail latency, worst first-token delay, failures and length stops. Report throughput and latency together.
- Keep the original [class deadlines](../README.md). As a sensitivity test, additionally require each timely request to start within 300, 500, 750 or 1,000 ms. Report the resulting goodput at each budget. These are individual request limits, distinct from a run-level P95 target. No single budget defines success for every application.
