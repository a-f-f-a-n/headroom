# Guarded v4 expansion protocol

Baseline commit c7bfef8 retains the earlier v4. Keep the 801–808 paired hardware comparison isolated. The [existing pass conditions](guarded_protocol.md) remain in force. Compare CPU policies on matched inputs and separate development replays from new stress tests. Stock hardware FCFS and a simulated FCFS policy are different controls.

The primary CPU question is whether projecting memory demand reduces wasted work without losing timely responses. Count all failures and separately report long-document, short-question and reasoning outcomes, first visible answers, streaming pace, cache pressure and planner cost. Use seeds 910–912, the two T4 roofline profiles, two cache sizes and interleaved reasoning, documents, chat and shared prefixes. Include Azure and BurstGPT timing samples. Keep generation quality separate. Compare FCFS, Nested WAIT, PASCAL phase and Cascade budget adaptations, v2 and guarded v4. Check v4 with growth prediction disabled.

Screen rates 2, 4, 6, 8, 12 and 16 on extended parcel streams. A rate passes only if each window passes 90% of arrivals, has no failed requests and its unfinished population grows by at most one during the middle half. Report the highest contiguous passing rate. This proxy cannot certify sustainable production capacity. Keep every rate even when it fails.

Research targets are +25% timely throughput, first-token P95 within 10% of v2, 50% fewer preemptions and recomputed tokens under pressure, +20 percentage points reasoning deadline attainment, no accuracy loss and under 1% scheduling overhead. Report failures to meet these goals. Keep original generation and deadline budgets for core comparisons. Treat model-size transfer, precision, speculation and thinking limits as separate controls.

## Reproducing the expansion

[Measured and simulated findings](v4_findings.md) · [Matched summary](../experiments/v4_summary.csv)

Use the development environment for `python -m benchmarks.simulation.expanded` and then `python -m benchmarks.reports.expanded_report`. Rerunning the simulations can change measured CPU overhead. To refresh the additional replay files without replacing the older ones, run the following in Python from the repository root.

```python
from pathlib import Path
from benchmarks.simulation.guarded_replay import run
from benchmarks.simulation.guarded_load import load_sweep
from benchmarks.simulation.guarded_burst import recovery
from benchmarks.simulation.sweep import write

for name, fn in [('parcel', run), ('load', load_sweep), ('burst', recovery)]:
    write(Path(f'experiments/v4_{name}.csv'), list(fn()))
```

Use the pinned tokenizers from the [regression setup](regression_reproduction.md) for `python -m benchmarks.reports.guarded_report results/gpu_guarded --local TOKENIZERS` and `python -m benchmarks.quality.parcel_format --local TOKENIZERS`. The second command is an exploratory parser for this prompt only.

For CPU generation install llama-cpp-python 0.3.38, Transformers 5.25.1 and Jinja2 in a separate Python 3.12 environment with the project dependencies. Place these files in a data directory. The runner checks all three digests.

- [Qwen3-0.6B Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) as qwen.gguf
- [GSM8K test](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl) as gsm.jsonl
- [LongBench](https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip) as long.zip

Run `python -m benchmarks.quality.cpu_answers DATA TOKENIZERS MODE` with base, kv8, lookup and thinking separately. The timing column is diagnostic on a shared CPU.

Run `python -m scripts.v4_notebook` with git history including 44146d1 to build the self-contained Colab notebook. The review runs on CPU. The optional T4 section embeds the transfer trial source at that revision. The 17 trials include one randomized triplet per setting for mixed traffic, prefix reuse, 1.7B, 4B and pressure, followed by a separate v4 thinking pair in fixed order. A single seed per setting is exploratory. Only the last trial limits reasoning based on active requests, leaving at least 128 tokens for an answer.
