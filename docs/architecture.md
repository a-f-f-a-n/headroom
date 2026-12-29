# How Headroom serves and measures a request

![Workload driver, execution, telemetry and inspection](architecture.svg)

The [pilot](../benchmarks/pilot.py) pins model and tokenizer revisions and writes a manifest before submitting the first request. The [runner](../headroom/engine/vllm_runner.py) schedules arrivals against a monotonic clock. The client measures delivery relative to intended arrival, including time spent waiting for submission. A separate sampler records GPU utilization.

## GPU execution

1. Stock async vLLM runs the native scheduler. Headroom trials load a [scheduler subclass](../headroom/engine/vllm_scheduler.py) into the same engine. Both use vLLM for model execution, cache allocation and streaming.
2. Calibrated v4 estimates batch time from a [T4 timing table](../headroom/engine/t4_mixed.json). It prioritizes ready decodes and limits prompt work to protect token cadence. Large prompts can consequently wait longer for their first token.
3. [Async v4](../headroom/engine/async_scheduler.py) can schedule another batch while GPU work is outstanding. Its [guard](../headroom/engine/inflight.py) records dispatch and retires the corresponding batch when the engine reports its output. Dispatch spacing alone cannot measure completed work.
4. The [monitor](dashboard.md) follows numeric client counters and scheduler events. Stock vLLM omits internal Headroom events. A separate [offline report](../benchmarks/capacity_report.py) checks archive digests, prompts, runtime versions and output boundaries before calculating latency, accuracy and deadline passes.

## CPU simulation

The CPU simulator is an independent discrete-event model. Its estimates support screening and diagnosis. Only GPU runs supply device utilization. See the [replay and timing study](slack_results.md) for gaps between the two paths.

## Scheduler Mechanism Decomposition

`SchedulerPolicy` separates concerns that papers often conflate:

1. **Request ordering (`order_waiting`, `order_running_for_batch`):** Determines queue priority.
2. **Admission control (`can_admit`, `admission_block_reserve`):** Gates entry using KV memory headroom before overflow.
3. **Batch construction (`build_batch`):** Allocates the token budget across decode tokens (stall-free priority) and chunked prefill slices.
4. **Preemption victim selection (`select_preemption_victim`):** Chooses which running request to evict and recompute when KV capacity is exceeded.
5. **Online estimation (`estimate_output_tokens`, `on_request_complete`):** Maintains non-oracle class-level EWMA output lengths.
