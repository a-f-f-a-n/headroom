# Architecture Overview

```mermaid
flowchart TD
    W["Workloads (6 seeded categories)"] --> SIM["Discrete-Event Simulator (CPU)"]
    W --> VLLM["Unmodified vLLM Runner (Colab GPU)"]
    POL["Modular Scheduler Policies\n(FCFS, RR, MLFQ, EDF, LSTF,\nCascade, NestedWAIT, PASCAL, Headroom)"] --> SIM
    VLLM --> REC["Structured Records (JSONL)\n+ GPU Samples (nvidia-smi)"]
    SIM --> REC
    REC --> CAL["Cost-Model Calibration\n(linear prefill/decode fit)"]
    CAL --> SIM
    REC --> MET["Metrics Collector\n(TTFT, TTFAT, TPOT, Goodput, Fairness)"]
    MET --> CH["Programmatic Charts (Matplotlib)"]
```

## Scheduler Mechanism Decomposition

`SchedulerPolicy` separates concerns that papers often conflate:

1. **Request ordering (`order_waiting`, `order_running_for_batch`):** Determines queue priority.
2. **Admission control (`can_admit`, `admission_block_reserve`):** Gates entry using KV memory headroom before overflow.
3. **Batch construction (`build_batch`):** Allocates the token budget across decode tokens (stall-free priority) and chunked prefill slices.
4. **Preemption victim selection (`select_preemption_victim`):** Chooses which running request to evict and recompute when KV capacity is exceeded.
5. **Online estimation (`estimate_output_tokens`, `on_request_complete`):** Maintains non-oracle class-level EWMA output lengths.
