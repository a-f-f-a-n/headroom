# How Headroom serves and measures a request

![Request path through simulation, vLLM and the monitor](architecture.svg)

![Workload driver, execution, telemetry and inspection](architecture.svg)

The [pilot](../benchmarks/pilot.py) pins model and tokenizer revisions and writes a manifest before submitting the first request. The [runner](../headroom/engine/vllm_runner.py) schedules arrivals against a monotonic clock. The client measures delivery relative to intended arrival, including time spent waiting for submission. A separate sampler records GPU utilization.

## GPU execution

1. Stock async vLLM runs the native scheduler. Headroom trials load a [scheduler subclass](../headroom/engine/vllm_scheduler.py) into the same engine. Both use vLLM for model execution, cache allocation and streaming.
2. Calibrated v4 estimates batch time from a [T4 timing table](../headroom/engine/t4_mixed.json). It prioritizes ready decodes and limits prompt work to protect token cadence. Large prompts can consequently wait longer for their first token.
3. [Async v4](../headroom/engine/async_scheduler.py) can schedule another batch while GPU work is outstanding. Its [guard](../headroom/engine/inflight.py) records dispatch and retires the corresponding batch when the engine reports its output. Dispatch spacing alone cannot measure completed work.
4. The [monitor](dashboard.md) follows numeric client counters and scheduler events. Stock vLLM omits internal Headroom events. A separate [offline report](../benchmarks/reports/capacity_report.py) checks archive digests, prompts, runtime versions and output boundaries before calculating latency, accuracy and deadline passes.

## CPU simulation

The CPU simulator is an independent discrete-event model. Its estimates support screening and diagnosis. Only GPU runs supply device utilization. See the [replay and timing study](slack_results.md) for gaps between the two paths.

## Five scheduling decisions

`SchedulerPolicy` separates five decisions:

1. **Request ordering (`order_waiting`, `order_running_for_batch`):** Determines queue priority.
2. **Admission control (`can_admit`, `admission_block_reserve`):** Gates entry using KV memory headroom before overflow.
3. **Batch construction (`build_batch`):** Allocates the token budget across decode tokens (stall-free priority) and chunked prefill slices.
4. **Preemption victim selection (`select_preemption_victim`):** Chooses which running request to evict and recompute when KV capacity is exceeded.
5. **Online estimation (`estimate_output_tokens`, `on_request_complete`):** Maintains non-oracle class-level EWMA output lengths.

## Request metadata

The [engine adapter](../headroom/engine/vllm_scheduler.py) owns vLLM queue operations and event logging. [Ordering](../headroom/engine/ordering.py), [admission](../headroom/engine/admission.py), [eviction](../headroom/engine/eviction.py) and [pacing](../headroom/engine/pacing.py) are separate CPU-testable decisions. [Policy configuration](../headroom/engine/policy_config.py) and [engine telemetry](../headroom/engine/telemetry.py) hold shared settings and observed state.

Use a trusted application to assign service targets before submitting a request. Do not let arbitrary clients choose their own priority or deadlines. The runner and the vLLM adapter share [ServiceTargets](../headroom/engine/service.py). This example uses seconds throughout.

```python
from vllm import SamplingParams
from headroom.engine.service import ServiceTargets

targets = ServiceTargets.from_item({
    "workload_class": "long_context",
    "ttft_slo_s": 1.2,
    "ttfat_slo_s": 1.2,
    "tpot_slo_s": 0.055,
    "e2e_slo_s": 18.0,
})
params = SamplingParams(max_tokens=256, extra_args=targets.extra_args())
```

Allowed classes are `interactive`, `long_context`, `shared_prefix` and `reasoning`. Omitted deadlines inherit class defaults. The visible-answer deadline may be disabled with `None`. When the entire Headroom metadata object is absent, the adapter uses interactive defaults even if the request ID begins with `rea-`. Invalid metadata raises a validation error, so validate before calling vLLM.

The adapter uses the engine's internal request ID as a lookup key, stores targets through preemptions and clears them on completion. TTFT governs prefill urgency, TPOT governs decode pacing and end-to-end slack informs queue ordering. The runner evaluates the visible-answer deadline separately. The CPU planner reads the same fields from the public request view. The old `infer_class_and_slo` helper remains available to explicitly decode historical IDs. Scheduling no longer calls it.
