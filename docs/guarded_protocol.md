# Guarded v4 test plan

The target is more all-deadline responses per second than v2 at six parcel requests/s without losing timely short questions or documents in aggregate. Report first-token P95 and maximum delivery gaps even when all deadlines pass. The cost model and controller come from the earlier regression study. Keep the original deadlines, reserve, request generator, completion rules and strict answer checker. The policy gets no output lengths. Treat any parcel improvement as workload specific.

Freeze eight new paired T4 seeds 801–808 with 96 requests per run, 960 MiB cache, Qwen3-0.6B. Randomize policy order inside pairs. Report paired differences with a 95% seed bootstrap interval and two-sided sign flips. Require the lower goodput bound above zero, no aggregate class losses, no lost strict correct answers, no failed or truncated requests and no skipped decoder turns before calling this a hardware win. Check output sequence changes. Retain v2 as the reference pending independent mixed traffic and cache-pressure evidence.

For offline screening, replay archived v2 lengths and arrivals from seeds 510 and 711–714 and independently check the earlier boundary traces 201–205. Compare v2, decode-first pacing and guarded v4 using the same simulator. Use empirical T4 intervals from 510, 711, 712 and perturb step durations by ±10%. Check v2 predictions against measurements. A CPU projection cannot pass the hardware gate.

## Reproduction guide

From the repository root in the development environment, run the following offline. The second command is an exploratory rate sweep. The third measures the time for pre-burst and burst work to finish after arrivals slow down.

```bash
python -m benchmarks.simulation.guarded_replay
python -m benchmarks.simulation.guarded_load
python -m benchmarks.simulation.guarded_burst
```

[Interpretation](guarded_results.md) · [Main rows](../experiments/guarded_replay.csv) · [Rate sweep](../experiments/guarded_load.csv) · [Burst recovery](../experiments/guarded_burst.csv)

The following separate command allocates a paid T4 using the official authenticated Colab CLI in PATH. Use a clean commit and a fresh output directory. The prior spend estimate of 9 CU rounds up the ledger at M76. Update it for any later spend. The runner checks balance and account activity, downloads and verifies the archive and stops its runtime. Use the tokenizer environment described in [regression reproduction](regression_reproduction.md) for the report.

```bash
python -m scripts.colab_pair --gpu T4 --campaign guarded --spent 9 --output results/gpu_guarded
python -m benchmarks.reports.guarded_report results/gpu_guarded
```

The report writes experiments/guarded_gpu.csv and experiments/guarded_gpu.json after archive, input and timing checks. The GPU policy uses actual grants. The historical CPU planner counted planned grants before simulated eviction. Starting at f115ab6 it records surviving grants. See [updated results](v4_findings.md). No simulated v4 preemptions occurred in the main study or exploratory load sweep.


## In-place revision before GPU testing

Use the updated `guarded_v4` implementation from f85bfd6 or its documented successor. The campaign name, seed pairs and evaluation criteria are unchanged. Record the source commit with each archive because the policy name alone no longer distinguishes the two revisions. The previous controller and its original CSVs remain at 90532d8. To reproduce the historical burst comparison, use the current guarded_burst.py driver with that checkout's modules and inputs.

The adaptive timing reserve follows ideas from [VelServe](https://arxiv.org/abs/2611.18392) and [Tokens in the Bank](https://arxiv.org/abs/2612.10091). The forecast draws on [Urgency](https://arxiv.org/abs/2612.33869) and [Caesura](https://arxiv.org/abs/2612.30744). Our simplified controller retains decoder priority. It leaves admission ordering and eviction scoring unchanged. The native trace reports margin_ms and extra_tokens, which describe the budget decision. Actual allocated work can be smaller. The native forecast uses remaining eligible prompt work and engine arrival timestamps. Replay uses prompts included in the initial simulated batch plan and intended arrivals. Both use only observed progress. The timing model assumes synchronous Qwen3-0.6B serving on a T4.
