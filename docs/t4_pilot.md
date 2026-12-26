# Does FCFS instrumentation preserve generation?

The initial test used Qwen3-0.6B, a Tesla T4, float16, vLLM 0.35.0 and Transformers 5.25.1. Each fresh process received the same 12 heterogeneous prompts at a configured 1.5 requests/s, seed 42, greedy decoding, prefix caching and no explicit KV cap. Context length was 8,192. Interactive and reasoning budgets were 96 and 3,072 tokens. Four warmups preceded measurement. See the [evaluation protocol](protocol.md) for controls.

## M24 • First pair

[Raw archive](../results/gpu_m24/artifacts.zip) · [Request differences](../results/gpu_m24/comparison.json) · [Usage](../results/gpu_m24/usage.json)

Each run completed 12 engine requests, seven answers and four combined SLO passes. Three interactive and two reasoning generations reached their limits. The stock run generated 12,066 tokens and the instrumented run generated 12,068. Four reasoning outputs and one interactive output differed. For rea-0008 both generations ended after 3,072 tokens. Stock emitted 176 answer tokens while the instrumented run emitted none. Matching lengths would hide that difference.

The stock run took 68.02 seconds and the instrumented run took 70.31 seconds. These are descriptive run times. The pair fails the exact-output criterion for estimating overhead. Eight stock streams and three instrumented streams delivered multiple tokens in at least one chunk. Use chunk arrival time for first visible text and omit per-token intervals when chunks group tokens. Replaying cumulative chunks through the pinned tokenizer reproduced all 24 answer timestamps or absences. Answer completion checks termination and visible output. It does not grade factual correctness.

## M25 • Within-runtime stock repeat

[Raw archive](../results/gpu_m25/artifacts.zip) · [Request differences](../results/gpu_m25/comparison.json) · [Usage](../results/gpu_m25/usage.json)

| Execution order | Output tokens | Seconds | SLO passes | Changed sequences vs first |
| --- | ---: | ---: | ---: | ---: |
| Stock | 11,685 | 67.10 | 2/12 | — |
| Instrumented | 11,769 | 69.09 | 4/12 | 6/12 |
| Stock repeat | 11,765 | 68.68 | 4/12 | 7/12 |

The instrumented process and final stock process differed on four requests. Stock alone changed seven sequences across repeats. Changing the scheduler is therefore unnecessary for divergence. This does not establish whether instrumentation also contributes. Asynchronous batch composition and numerical variation are hypotheses. No causal overhead estimate, policy ranking or confidence interval follows from one seed and repeated prompts. All five processes across M24 and M25 had the same five length stops. Replaying all 60 records found no timestamp ordering or decoded answer boundary mismatches.

Before expanding the policy matrix, isolate generation variability with single-sequence execution, compare stock replicates again and separately increase both token budgets to measure censoring. Single-sequence results cannot characterize continuous batching. Preserve the original limits for direct replications.

## Reproduce

Use the protocol's paid runner with `--repeat-stock` for M25. A divergence exits nonzero after saving the archive. Recheck the saved results locally without allocating a runtime. The optional decoder requires Transformers 5.25.1, Jinja2 and access to the pinned tokenizer. Omit the tokenizer option for an offline audit without decoding.

```bash
python -m scripts.pilot_report results/gpu_m24 --tokenizer hub
python -m scripts.pilot_report results/gpu_m25 --tokenizer hub
```

The report checks the recorded digest and controls. It catches only the specific output divergence exception. Each difference includes a zero-based index, generation lengths, answer token counts and termination. The ledger's prior spend is a conservative allowance for delayed billing. The balance fell from 397.40 to 397.00 CU by the immediate post-run check. Provider balances can lag and cover the whole account.
