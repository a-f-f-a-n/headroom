# Demonstrating Headroom

Start with the README CPU demo. On seed 42 with the illustrative 400-block config, 32 arrivals and 4 RPS, the complete-run request goodputs were 0.354 (FCFS), 0.632 (Nested WAIT) and 0.572 (v2). This one demonstration is separate from the calibrated sweep. Filter a delayed request across policies, inspect its event list, then show where the KV samples approach capacity. A preemption event establishes a decision. A coincident utilization peak alone cannot establish its cause.

## Reading the files

- Each directory holds one policy. `records.jsonl` follows `headroom.types.RequestRecord`, in seconds since the run origin. Join request IDs within the same workload only. The simulator records exact emission times. GPU metadata includes cumulative stream counts and timestamps, finish reason, token IDs and visible answer span. Generation completion, structural answer completion and semantic correctness are different.
- `trace.jsonl` contains admissions, preemptions, phase transitions when available and sampled KV usage (fraction). Use event times, since simulation KV samples are appended after request events. The plot shows elapsed intervals including stalls. A real GPU prefill interval can include host and delivery time. Gold indicates an unknown phase. Legacy events use a separate scheduler clock. The viewer never infers the old first schedule from TTFT.
- `summary.json` contains configuration and metrics. Eligibility and pass counts clarify component coverage. The GPU pilot adds `manifest.json` for provenance and `gpu_samples.json` for device measurements. Use `headroom compare LEFT RIGHT` on matched pilot directories. A mismatch returns nonzero. Inspect the differing IDs before comparing speed.
- To inspect historical artifacts use `headroom visualize results/gpu_m6/w1_mc_06b__*__s42 --output results/tmp/legacy.html`. Historical status stays unknown. Keep original files unchanged.

## Questions to defend

**Why can a short prompt have poor tail latency?** Autoregressive decoding emits successive tokens while retaining keys and values for the preceding context. Continuous batching adds requests at step boundaries. A large prefill can delay existing decodes. A full KV pool can delay admission despite spare compute. Inspect the batch plan in `headroom/schedulers/base.py`, then the projected-block check in `headroom/simulator/engine.py`.

**What does the roofline fit capture?** Concurrent decodes amortize weight reads. Growing context increases KV traffic. The cost model in `headroom/simulator/config.py` approximates these effects with fitted step costs. M10 throughput error conditions on known lengths and does not establish kernel bandwidth saturation. That requires device profiling.

**Why preserve generated tokens on preemption?** The emitted prefix has already reached the client. Evicting KV requires another prefill over that history. Resetting generated output had duplicated timestamp observations. The replay regression in `tests/test_traces.py` checks one observation per simulated token.

**Can a faster first token make reasoning useful sooner?** The first token may be hidden reasoning. A delimiter alone carries no answer. Inspect `answer_boundary` and the truncated generation tests. Evaluate semantic accuracy separately using task-specific references.

**How does the scheduler avoid future information?** The simulator keeps target lengths on RequestSpec. Ordinary RequestView instances omit oracle fields' values. Ridge uses admission features and an estimate of remaining length. A held-out workload can still reuse a template, so the mode split is weaker than a prompt-family split.

**Why could a higher throughput policy lose?** Late or incomplete answers consume compute but contribute zero compliant goodput. Plot the Pareto frontier and inspect missed deadlines. The M15 ceiling depends on both a latency target and queue growth. It is a finite-window screening result.

**What would change your conclusion?** Repeat on matched GPU versions, models and arrival traces with independent seeds. Compare full outputs first. Measure overhead against stock FCFS. Check whether the reserve trade-off survives long runs and different memory budgets. Report uncertainty even when differences favor the proposed method.
