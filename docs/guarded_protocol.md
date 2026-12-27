# Guarded v4 test plan

The target is more all-deadline responses per second than v2 at six parcel requests/s without losing timely short questions or documents in aggregate. Report first-token P95 and maximum delivery gaps even when all deadlines pass. The cost model and controller come from the earlier regression study. Keep the original deadlines, reserve, request generator, completion rules and strict answer checker. The policy gets no output lengths. Treat any parcel improvement as workload specific.

Freeze eight new paired T4 seeds 801–808 with 96 requests per run, 960 MiB cache, Qwen3-0.6B. Randomize policy order inside pairs. Report paired differences with a 95% seed bootstrap interval and two-sided sign flips. Require the lower goodput bound above zero, no aggregate class losses, no lost strict correct answers, no failed or truncated requests and no skipped decoder turns before calling this a hardware win. Check output sequence changes. Retain v2 as the reference pending independent mixed traffic and cache-pressure evidence.

For offline screening, replay archived v2 lengths and arrivals from seeds 510 and 711–714 and independently check the earlier boundary traces 201–205. Compare v2, decode-first pacing and guarded v4 using the same simulator. Use empirical T4 intervals from 510, 711, 712 and perturb step durations by ±10%. Check v2 predictions against measurements. A CPU projection cannot pass the hardware gate.

## Reproduction guide

From the repository root in the development environment, run the following offline. The second command is an exploratory rate sweep.

```bash
python -m benchmarks.guarded_replay
python -m benchmarks.guarded_load
```

[Interpretation](guarded_results.md) · [Main rows](../experiments/guarded_replay.csv) · [Rate sweep](../experiments/guarded_load.csv)

The following separate command allocates a paid T4 using the official authenticated Colab CLI in PATH. Use a clean commit and a fresh output directory. The prior spend estimate of 9 CU rounds up the ledger at M76. Update it for any later spend. The runner checks balance and account activity, downloads and verifies the archive and stops its runtime. Use the tokenizer environment described in [regression reproduction](regression_reproduction.md) for the report.

```bash
python -m scripts.colab_pair --gpu T4 --campaign guarded --spent 9 --output results/gpu_guarded
python -m benchmarks.guarded_report results/gpu_guarded
```

The report writes experiments/guarded_gpu.csv and experiments/guarded_gpu.json after archive, input and timing checks. The GPU policy uses actual grants. The CPU planner counts planned grants before simulated eviction. No simulated v4 preemptions occurred in the main study or exploratory load sweep.
