# Follow-up GPU campaign

## Design frozen before the load sweep

Use fresh processes per policy with four warmups. Preserve the same model revision, workload, seed, arrival offsets, KV cap and token limits inside each group. Shuffle policy order with a deterministic group seed. Use the full drain time for run-level goodput and track queue growth in the middle of each trace. Record physical GPU identity per run. Compare only within matched groups.

- Controls use the original seed 42 and twelve heterogeneous prompts. Test stock twice at one sequence. Increase natural interactive and reasoning limits from 96 and 3072 to 256 and 6144. Target less than 5% length termination. Use separate forced lengths of 96 and 1536 for the matched-work comparison. Ignore answer metrics for forced lengths.
- Test batch invariance independently on L4. [vLLM 0.35.0 requirements](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/batch_invariance.md) exclude T4. Compare repeated greedy stock generation in both settings.
- Screen stock and adaptive v2 on 64 graded requests at 2, 8, 24 and 48 RPS. Use a 960 MiB KV budget on 0.6B, enough for one 8192-token context. The prompts mix short and long table lookups. One independent jitter per arrival slot preserves offered rate. Accuracy requires a complete answer and the exact six digits after trimming surrounding whitespace. This tests retrieval and format following. General answer quality remains outside this test.
- Screen eight schedulers at 24 RPS. Native vLLM priority favors the short interactive class. Screen burst, regime, shared prefix and low load separately. Use uncapped comparisons on larger models.
- Freeze stock and adaptive v2 for primary evaluation regardless of screening results. Use a separate parcel-tag template at 24 RPS, 96 requests per seed, seeds 101 through 105. Use paired seed bootstrap intervals with 10000 resamples. The primary contrast is adaptive minus stock completed-answer SLO goodput. Also report quality-adjusted goodput, tails, queue growth, accuracy, failures and preemptions. Report the largest contiguous 90% pass rate with nonincreasing queue and zero failures as an exploratory bracket only. Short traces cannot establish a sustainable limit.

## CPU checks and privileged references

Run `python -m benchmarks.campaign_preflight` with Transformers 5.25.1 to reproduce [the context audit](../experiments/campaign_preflight.json). All 2504 scheduled prompt executions across 50 processes fit in 8192 tokens including their generation allowances. The largest total was 6236. Repeated inputs are included in these counts.

Run `python -m benchmarks.simulation.oracle_sweep` for [220 simulated oracle replays](../experiments/oracle.csv). These use the same windows and scoring as [the original sweep](../experiments/sweep.csv). At 192 blocks and 0.50 RPS, FCFS, adaptive v2, oracle SJF and oracle SRPT averaged 0.3143, 0.3282, 0.3259 and 0.3259 SLO-compliant departures/s. Mean window P95 first-token times were 4.90, 1.22, 1.06 and 0.91 seconds. The oracle schedulers receive target output lengths. Their objectives differ from maximizing deadline goodput, so they provide references without a guaranteed upper bound.

## M30 • Serial and batched T4 controls

[Archive](../results/gpu_controls/artifacts.zip) · [Run report](../results/gpu_controls/report.json) · [Ledger](../results/gpu_controls/usage.json)

| Control | Stock | Comparison | Changed token sequences |
| --- | ---: | ---: | ---: |
| One sequence, original limits | 136.20 s | 138.34 s, stock repeat | 0/12 |
| Up to 32 sequences, larger limits | 147.45 s | 178.50 s, instrumented | 6/12 |
| Up to 32 sequences, forced lengths | 39.80 s | 40.27 s, instrumented | 4/12 |

Serial execution also matched all termination reasons. In [M25](t4_pilot.md) stock repeats at 32 sequences changed seven outputs. The new observation is consistent with a batching effect. Shape, timing and kernel choices can all change with concurrency. This experiment cannot isolate the mechanism.

With 256 interactive and 6144 reasoning tokens, stock completed 11 answers and passed eight combined deadlines. Instrumented FCFS completed ten and passed seven. All three length stops came from the same underlying KV reserve question repeated with two ID prefixes. None of these three streams reached a visible answer. Censoring fell from 5/12 per run to 3/24 pooled, still above the exploratory target. These are paired reruns of one small prompt mix.

Forced lengths produced 9792 output tokens per process. The 0.4708 s increase (1.18%) is descriptive and includes run variation. A single pair cannot separate instrumentation cost from run order or timing noise. Forced continuations include tokens after natural termination and are excluded from answer and quality comparisons.

## Additional calibration after M30

Because 6144 reasoning tokens still censored three generations, allow 12288 with 16384 context on the same mixed prompts. Keep interactive generation at 256. Estimate fixed-work overhead on new seeds 51–55 at the original forced limits. Randomize the order within each seed and bootstrap the five paired relative makespan changes. [Additional context checks](../experiments/extra_preflight.json) use `python -m benchmarks.campaign_preflight --extra`.

## Exploratory additions after the first six rate runs

Both policies passed all deadlines at 2 RPS and missed the 90% target at 8. Add 4 and 6 RPS on the same development seed in a later T4 session. Treat these as follow-up probes. With two strictly formatted answers at 2 RPS, inspection revealed extra prose around correct values. Retain the original exact score and report a secondary retrieval check. It requires completion and the set of all standalone six-digit values to equal the singleton gold value. This can still accept negation, and cannot assess general language quality. Define it before inspecting held-out outcomes.

### Secondary contrast

The 24 RPS parcel experiment was nearly entirely late. Keep that primary result. Before looking at the 4 and 6 RPS refinement, schedule five new paired parcel runs at 6 RPS (seeds 201–205). Keep 96 requests, the 960 MiB cap, 0.6B model, deadline definitions, scoring and bootstrap procedure fixed. This follow-up uses a template already observed at high load. Report separately as exploratory.

## M34 • Primary T4 experiment

[Raw archive](../results/gpu_primary/artifacts.zip) · [Trial metrics and contrasts](../results/gpu_primary/report.json) · [Simulation replay](../results/gpu_primary/replay.json) · [Usage](../results/gpu_primary/usage.json)

On a T4 at 24 requests/s neither policy served this mix within the target. All 960 answers terminated normally. The 96 requests per seed covered about four seconds of arrivals and took about 10.7 seconds to drain from the start. All but one of 480 paired token sequences matched. The controls included the same 960 MiB KV cap, vLLM 0.35.0, model revision, chat template and arrival offsets. Stock ran first on four of five seeds despite randomized order. Timing differences may include order effects.

| Parcel lookup, five seeds | Stock FCFS | Adaptive v2 |
| --- | ---: | ---: |
| First token within deadline | 134/480 | 259/480 |
| First answer within deadline | 134/480 | 259/480 |
| Time per output token within deadline | 25/480 | 27/480 |
| End to end within deadline | 394/480 | 480/480 |
| All deadlines met | 0/480 | 3/480 |
| Strict format and correct | 0/480 | 0/480 |
| Exploratory value retrieval | 425/480 | 426/480 |
| Mean P95 first token | 5.918 s | 5.654 s |
| Mean change in requests awaiting first token | +25.6 | +11.2 |
| Mean sampled GPU utilization across runs | 94.8% | 94.2% |

Adaptive minus stock goodput averaged +0.0578 requests/s. The paired bootstrap interval was [+0.0177, +0.0980]. Only three seeds had nonzero differences. A two-sided exact sign-flip sensitivity check across the five pairs gave p = 0.25 under exchangeable signs. The bootstrap resamples only the five observed differences, all nonnegative. Its positive lower bound is weak evidence here. Strictly correct deadline goodput was zero throughout. The data do not support a dependable operational improvement.

At 8 RPS on the station template, stock met 23/64 combined deadlines and adaptive v2 met 6/64. Stock passed the per-token deadline 23 times and adaptive seven. At 24 RPS none of eight schedulers passed more than one combined deadline on the 64-request screen. The observed low first-token tail for PASCAL-inspired scheduling (4.149 s vs 4.289 s stock) is a single-run observation. Only instrumented policies expose preemptions. Instrumented FCFS recorded two and adaptive v2 recorded zero in that screen.

The change in requests awaiting a first token counts outstanding requests just before the 25% and 75% arrival indices. It includes prefill, so it is a proxy for backlog rather than a direct scheduler queue count. Each goodput denominator includes initial idle time and drain. Utilization is sampled through nvidia-smi and cannot isolate individual operators.

### Simulator check

Replaying the ten observed length traces against the frozen T4 roofline model yielded 46.03% mean absolute percentage error in makespan and 4.551 seconds mean absolute error in P95 first-token latency. Each pair used the adaptive trace's observed 137 blocks of 64 tokens for both policies. The replay conditions on observed generation lengths. It cannot assess length prediction. These errors limit quantitative use of the original simulated load estimates.

## M35 • Boundary probes and second five-seed experiment

[Archive](../results/gpu_boundary/artifacts.zip) · [Measurements](../results/gpu_boundary/report.json) · [Simulator check](../results/gpu_boundary/replay.json) · [Usage](../results/gpu_boundary/usage.json)

![T4 station lookup load sweep and parcel lookup paired goodput changes](t4_campaign.png)

On the development seed the highest contiguous passing grid points were 4 requests/s under stock and 6 under adaptive v2. The next tested points, 6 and 8 respectively, failed. Both policies showed zero growth in outstanding pre-first-token requests on this seed at 2 through 8 RPS. The 4 and 6 measurements ran in a later T4 allocation. The single-seed difference did not carry over to the parcel tasks.

At 6 RPS over seeds 201–205, stock passed 386/480 requests (80.4%) and adaptive passed 385/480 (80.2%). Mean goodput was 4.737 and 4.724 answers/s respectively. The paired difference was −0.013 answers/s, with 95% bootstrap interval [−0.076, +0.037]. Only one generated sequence changed between policies. Each policy passed 386 per-token deadlines. Stock met all 480 first-token deadlines and adaptive met 479. All 960 generations reached natural termination. Both retrieved 420/480 values under the exploratory rule and zero met the strict answer format. Neither policy achieved the target.

The replay makespan error dropped to 6.41% here, while P95 first-token mean absolute error remained 1.267 s. At lower load, arrival times dominate elapsed duration. This is weak evidence of timing fidelity. A controlled follow-up should vary prefill token budget and isolate stalls between streamed chunks. No preemptions were observed for adaptive v2 in these five lower-rate runs.

Run `python -m benchmarks.plots.plot_campaign` after installing the analysis extra to regenerate the figure.

## M37 • Larger context and replicated overhead

[Archive](../results/gpu_followup/artifacts.zip) · [Trial metrics](../results/gpu_followup/report.json) · [Usage](../results/gpu_followup/usage.json)

Increasing the reasoning limit to 12288 and context to 16384 did not reach the target. Both policies completed 10/12 answers. The same reserve question at IDs 7 and 8 again consumed its entire allowance without a visible answer in both runs. Stock took 547.25 seconds and instrumented FCFS took 544.69 seconds. Six generations differed. This outcome argues against raising the global cap again based on the duplicated question.

Across five independent fixed-work seeds the mean relative makespan change for instrumented vs stock was −0.15% (paired bootstrap 95% interval −0.97% to +0.64%, two-sided sign-flip p = 0.75). Three pairs ran instrumented first and two stock first. Every pair matched per-request token counts. The sequences themselves differed on 22 of 60 requests. The experiment detects no consistent overhead on this workload. It does not show a speedup or establish zero overhead in other conditions.

## M39 • Workload sensitivity and T4 worker profile

[Archive including PyTorch traces](../results/gpu_diagnostics/artifacts.zip) · [Report](../results/gpu_diagnostics/report.json) · [Usage](../results/gpu_diagnostics/usage.json)

Each row is one 12-request pair on seed 42. Natural generations used 256 interactive and 6144 reasoning tokens.

| Traffic | Stock SLO passes | Adaptive v2 SLO passes | Changed sequences |
| --- | ---: | ---: | ---: |
| Low load | 7 | 7 | 5 |
| Bursty | 7 | 3 | 5 |
| Shared prefix | 12 | 12 | 0 |
| Regime shift | 8 | 8 | 1 |

The burst regression deserves investigation. Stock generated 17943 tokens and adaptive 15822, with different truncation counts. No adaptive preemptions were recorded on these four trials. Low load here is the existing 0.7 requests/s generator. It can still overlap long streams.

### Profile excluded from comparisons

The separate 16-request instrumented FCFS trial used graded tables at 8 RPS and a 960 MiB KV budget. The PyTorch worker trace recorded 28816 kernels. Across 2.575 s between first launch execution and final kernel completion, the union of kernel intervals covered 2.059 s (80.0%). The largest kernel by summed time was kernel_unified_attention at 1.380 s. CPU time in cudaEventSynchronize summed to 1.303 s. It can overlap execution on the GPU. Adding these times would double-count work. Inter-kernel gaps can include transfers, profiling effects or gaps between requests. These measurements cannot establish bandwidth saturation, or explain timing differences between policies. Nsight Systems was present on this runtime. The raw worker trace and summary are inside profile-0 in the archive. Use PyTorch traces only for diagnosis.

## M41 • Model size and uncapped memory

[Raw archive](../results/gpu_sizes/artifacts.zip) · [Report](../results/gpu_sizes/report.json) · [Usage](../results/gpu_sizes/usage.json)

At 24 RPS on the same 64 station lookups, stock and adaptive v2 matched token sequences within each model. The 1.7B pair returned 20 strictly correct answers per run, and the 4B pair returned 39. Both sizes retrieved the correct value 60 times per run under the relaxed rule. Neither policy met any combined deadlines at this offered load. Adaptive peak KV occupancy was 34.4% and 87.2% respectively. The smaller 0.6B development sweep used an explicit KV cap, so it is not an otherwise identical size comparison.

The heavier 4B workload ran with no explicit KV cap. It mixed 14 long-context requests, seven reasoning requests and three interactive requests. Adaptive reached full KV occupancy with one traced preemption. Stock preemptions are unobserved. Both policies completed seven answers, hit length limits on 17 and passed zero combined deadlines. Adaptive took 534.29 s versus 575.64 s for stock, but also generated 29265 vs 31857 tokens. Six outputs changed. A speedup claim would confound timing with reduced work.

## M42 • Simulator sensitivity

After seeing the original prediction errors, we tested a single multiplier on the frozen simulator's prefill cost. [Grid and per-trial predictions](../experiments/prefill_sensitivity.json) come from `python -m benchmarks.analysis.refine_prefill`. Minimize mean absolute percentage error of makespan over eight development station traces (2, 8, 24 and 48 RPS, both policies). The grid from 0.25 through 1.25 in increments of 0.05 selected 0.65. The default simulator configuration is unchanged.

| Parcel workload | Original duration error | Adjusted duration error | Original P95 TTFT error | Adjusted P95 TTFT error |
| --- | ---: | ---: | ---: | ---: |
| 24 RPS | 46.03% | 1.87% | 4.551 s | 0.368 s |
| 6 RPS | 6.41% | 0.89% | 1.267 s | 0.128 s |

Duration errors are absolute percentage means and P95 errors are absolute means across ten trials per rate. Only the station trials contributed to parameter selection. The decision to try a prefill adjustment followed inspection of parcel results. Validation on unseen workloads remains necessary. Recorded output lengths, the short table tasks, and this specific GPU and engine version all constrain interpretation. The coefficient may compensate for modeling errors elsewhere.

## M43 • L4 batch invariance

[Full retry](../results/gpu_retry_l4/artifacts.zip) · [Report](../results/gpu_retry_l4/report.json) · [Earlier partial archive](../results/gpu_l4_partial/artifacts.zip) · [Partial report](../results/gpu_l4_partial/report.json)

One allocation attempt timed out without a runtime. In the next L4 session the two default runs changed five sequences and the first invariant trial timed out before a manifest was saved. The downloaded default files matched independent backups. The following L4 session ran invariant first and completed all four runs. With VLLM_BATCH_INVARIANT=1 both repeats produced 11676 tokens. All 12 sequences, answer counts and termination reasons matched within the pair. With default settings three sequences differed and the runs generated 11792 and 11530 tokens. All four completed seven answers each. Invariant runs took 41.73 and 42.25 seconds, versus 32.81 and 32.66 seconds by default. Run order, unequal work and the single workload limit inference. This demonstrates reproducibility on one paired test. It does not guarantee invariance across policies, seeds or model sizes.

## Reproduction and accounting

The eight follow-up archives contain 3904 executions across 79 completed trials. Counts include repeated inputs, forced generations and a separate 16-request profile. The two incomplete invariant jobs are excluded. [Session ledger](../experiments/colab_usage.csv) covers the original pilot attempts and follow-up allocations. Multiplying CLI session duration by observed CU/hour estimates 6.49 CU for 13 sessions. This excludes assignment latency and may differ from billing. Colab reported 394.55 CU at follow-up shutdown and 200.00 before the next assignment after an idle gap. The cause of that change is unknown. No project runtime spanned the gap. The last live check showed 196.92 CU and zero active assignments.

Rebuild the reports locally from the repository root with the project installed and Transformers 5.25.1 plus Jinja2 available. The report command retrieves pinned tokenizers unless given a local root containing size-named snapshots. No GPU is needed for this step.

```bash
python -m scripts.campaign_report results/gpu_primary
python -m scripts.campaign_report results/gpu_l4_partial --partial
python -m benchmarks.simulation.campaign_replay results/gpu_boundary
python -m benchmarks.analysis.refine_prefill
```

For a new paid run, use a clean checkout and a signed-in Colab CLI 0.8.1. Check usage first. Set PRIOR_CU to the cumulative project estimate plus an allowance for reporting delay. Each command allocates a GPU and uses a new directory. Run sequentially. The named runner checks usage, stages Git HEAD, checkpoints every six trials, verifies downloads and requests shutdown. Confirm zero remaining project assignments with the CLI. A runner killed externally may need scoped cleanup as described in [the protocol](protocol.md).

```bash
colab usage
python -m scripts.colab_pair --campaign primary --gpu T4 --spent "${PRIOR_CU:?Set prior spend}" --output results/tmp/new-primary
```

Other T4 campaign names are controls, boundary, followup, diagnostics and sizes. Use invariant_first on L4. To reproduce the original settings exactly, check the commit and job list in each usage.json. Grouped campaigns have a one-hour ceiling for primary, boundary, followup, diagnostics, sizes and generalization. Others use 30 minutes. The runner can shorten these windows for budget or reserve constraints.
