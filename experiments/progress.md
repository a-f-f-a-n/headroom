# Research progress · M13–M96

> Historical record. See the [study index](../docs/history.md) for later work.

## M13 • Measurement repair
- [Contract and evidence](../docs/validation.md), [replay inventory](legacy_audit.csv). Historical termination cannot be recovered. Preserved all prior files.
- Fixed answer boundary, timestamp, scheduling and deadline logic. CPU tests exercise synthetic chunks and trace joins. GPU clock ordering and actual tokenizer need a live pilot. Zero CU spent.
- Local Python 3.12 editable install, Ruff and 72 tests passed. Remote workflow remains unverified.
- Next hypothesis: KV pressure changes the load at which deadline goodput falls. Compare paired traces before changing policies.

## M14 • Trace controls and pilot
- [Protocol](../docs/protocol.md) fixes held-out windows, rates, scoring and hardware controls. 75 tests passed. A CPU pilot exposed preemption restarting generation and duplicating timestamps. The engine now replays emitted history as prefill, retains output and timestamps, and timestamps first actual work after admission rollback.
- Official Colab CLI requested interactive Google authorization. HF model API returned 403 on this host. Pilot CLI and CPU input pairing tested. Qwen tokenizer, GPU lifecycle, output equivalence and cost remain unverified. Zero CU spent.

## M15 • Saturation
- 440 paired CPU runs complete. See protocol for grid refinement and limits. Replay and Pareto tests passed. No hardware capacity claim. Zero CU.
- Adaptive v2 missed the 192-block cutoff by one request at 0.30. Investigate whether excessive reserve hurts light-load admission. Freeze Azure evaluation and test changes on separate synthetic seeds.

## M16 • Reserve and predictor
- [Results](../docs/ablation.md) include 105 ablations, eight prediction cells and nine historical GPU cost replays. No new GPU measurement or spend. Elastic reserve improved one mixed regime but remains experimental.
- Next hardware test should compare v2 and elastic only after stock vs instrumented FCFS, output and overhead checks. Elastic currently exists only in simulation.

## M17 • Reproduction and interview demo
- Fresh Python 3.12 install from the staged tree passed pip check, Ruff and 80 tests. The audit matched the saved CSV byte for byte. Demo generated 96 rows. The filter logic matched one ID across three policies and isolated 59 misses. Historical M6 directories loaded on separate clock axes. No visual browser review.
- [Interview guide](../docs/interview.md) and [protocol](../docs/protocol.md) describe controls, raw schemas and remaining checks. No historical results modified. No push or remote CI run. Zero CU.
- Hardware gates still open: authorized Colab usage, model access, template and termination checks, matched outputs, GPU profiling and instrumentation overhead. Then run paired pilots before extrapolating a compute budget. Independent natural prompt families and third-party benchmark validation remain open.

## M18 • Model and scheduler preflight
- Verified all three pinned Qwen3 tokenizers on CPU. Ran 288 input checks, plus answer boundary probes. Extended the GPU pilot with the experimental reserve rule and verified reserve/admission behavior on CPU. Ruff and 81 tests passed.
- The first Colab login returned 397.40 CU and 0.00 CU/hour. It did not persist across processes. A subsequent usage query required authorization. No allocation or GPU measurements. Always recheck live balance.

## M19 • Paired pilot automation
- Staged a bounded stock vs instrumented FCFS pilot for the official Colab CLI. Local tests exercise budget rejection, paired output checks, upload failure, digest mismatch and named-session cleanup. Live balance must be available across CLI processes before starting the GPU run. No additional CU used.

## M20 • Colab transfer failure and recovery

- Attempt pair02 used commit `870e655` on a T4 at 1.32 CU/hour. Both immediate readings were 397.40 CU. Recheck for delayed billing before the next allocation. Colab acknowledged unassignment with HTTP 204.
- The Contents API accepted the source upload (HTTP 201). The kernel raised FileNotFoundError for `pilot.zip` before installation. Neither policy ran. There are no measurement artifacts from this attempt.
- The runner now locates the source by digest across the filesystem root, /content and kernel working directory. It writes results beside that source for download. Separate stages identify failures and preserve the original benchmark error when partial collection fails. Local tests cover different roots, a stale archive, failed setup, failed installation, missing partial results and scoped shutdown. Live validation is pending.

## M21 • GPU measurement checks

- Added monotonic timestamps alongside wall time and retained utilization samples when power is unavailable. Pilot verification checks source commit, policy, request IDs, output lengths, GPU sample counts and clock order. See [protocol](../docs/protocol.md).
- CPU fixtures exercise missing samples, wrong IDs, mismatched source and unavailable power. No new allocation or hardware results.

## M23 • GPU dependency resolution

T4 attempts pair03 and pair04 verified source transfer and stopped during installation. Both reported 397.40 CU immediately before and after and 1.32 CU/hour while allocated. M22 added installer diagnostics. The Colab Python version was 3.13.18. Local uv resolution reproduced an incompatible huggingface-hub requirement across vLLM 0.35.0 (>=2) and Transformers 5.16.1 (<2). Pin Transformers 5.25.1 for GPU use. Keep the original M18 CPU evidence attributed to its actual version.

## M24 • First paired T4 inference

[Verified transfer](../results/gpu_m24/usage.json) and [raw results](../results/gpu_m24/artifacts.zip) at eee32e1. The [5.25.1 CPU preflight](qwen_preflight_525.json) reproduced the 288 input checks. Both 12-request runs had seven completed answers, five length stops and four combined SLO passes. Five outputs diverged. Timing cannot isolate instrumentation overhead. The runtime stopped and the account read 397.30 CU with zero assignments. Next control adds a second stock run after the instrumented process with identical parameters.

## M25 • Stock repeat and decoding audit

[Results and limitations](../docs/t4_pilot.md). T4 control at a6cae0e. Seven of twelve stock outputs changed between repeats. All 60 records across M24 and M25 passed clock ordering and decoded boundary checks. Exact parity failed, so policy ranking and instrumentation overhead remain unresolved. Both archives were downloaded and digest checked. Final live query showed 397.00 CU, 0.00 CU/hour and zero assignments.

## History rewrite note

All 30 commits were rewritten to `a-f-f-a-n <affangazi0@gmail.com>`. Raw immutable GPU archives in `results/gpu_m24/` and `results/gpu_m25/` retain their original commit IDs inside `usage.json` and `artifacts.zip` so `scripts.pilot_report` verification stays exact (`096eeee` → `eee32e1`, `35457c3` → `a6cae0e`).

## M26–M30 • Reproducibility controls and preregistration

[Design, CPU checks and T4 controls](../docs/campaign.md). Verified the downloaded archive before shutdown. Serial stock repeats matched, but continuous batching still showed variation. The extended limits missed the 5% truncation target. The three remaining stops shared one underlying question. Separate the controlled decode experiment from natural goodput.

## M31–M34 • GPU primary comparison

Completed 26 T4 trials and 1984 requests under 0.6B, including 960 held-out executions. Three adaptive requests and zero stock requests passed all deadlines on the five paired seeds. No strict quality-adjusted gain. The T4 simulator had 46% makespan error on these traces. [Analysis and evidence](../docs/campaign.md).

## M35–M43 • Completed follow-up

[Complete report and reproduction commands](../docs/campaign.md) · [Compute ledger](colab_usage.csv). Verified 3904 request executions in eight archives and reproduced all eight JSON reports offline. No reliable completed-answer advantage across five seeds at 6 RPS. The fixed-length interval included zero. The 4B natural-pressure trial was heavily censored. One full L4 batch-invariant pair reproduced all sequences. Keep the exploratory prefill correction separate from the original simulator. Total estimated spend including earlier pilots was 6.49 CU. No active assignment remained.

## M44–M61 · Mixed traffic and Adaptive v3

[Mixed design](../docs/mixed_protocol.md) and [results](../docs/mixed_results.md) cover 600 initial runs, 600 follow-ups, 200 cost sensitivity runs and 1,200 independent replication runs. [GPU protocol](../docs/paced_protocol.md) and [results](../docs/paced_results.md) cover the separate 372 executions across two T4 sessions. The recovery archive contains six completed runs and the continuation contains the other six. The simulation gain did not transfer reliably. Colab reported 196.47 CU, 0 CU/hour and no active assignments at the last check. The [ledger](colab_usage.csv) estimates 7.08 CU across recorded sessions.

## M63–M76 · Diagnosing the parcel regression

The [frozen design](../docs/regression_protocol.md) and [paper review](../research/regression_review.md) motivated tests of scheduling order, reserve size and the token limit. [Results](../docs/regression_results.md) cover 31 verified T4 runs, including 25 matched comparisons, five more concurrency settings and one serial replay. The [trace viewer](decoder_view.html) covers seed 510. [Further checks](../docs/transfer_checks.md) include 720 public-trace simulations. The [reproduction guide](../docs/regression_reproduction.md) requires no GPU.

The runner recorded a successful stop and a balance of 195.44 CU, down 0.92 from its initial reading. The 2,737-second wall-time estimate is 1.00357 CU at 1.32 CU/hour, including setup and teardown. The cumulative time-based estimate is 8.08 CU. The follow-up environment lacked a live keyring for another independent usage check.

## M77–M79 · Guarded v4

[Protocol and commands](../docs/guarded_protocol.md) · [CPU results](../docs/guarded_results.md). The candidate keeps the v2 memory reserve, applies decoder priority and budgets mixed work from the tightest stream's time margin. The 270 main simulations and 100 exploratory load runs overlap at 6/s. No new hardware time was used.

## M80–M81 · Guarded v4 update

[Results](../docs/guarded_results.md) compare the adaptive margin and first-token forecast with the original 90532d8 controller. The main and load CSVs were regenerated and the unchanged control rows checked against the earlier revision. A separate [burst replay](guarded_burst.csv) measures clearance of outstanding work. No GPU credits were used.

## M82–M88 · Guarded v4 hardware and transfer checks

[Protocol](../docs/v4_expansion.md) · [Findings](../docs/v4_findings.md). The paired hardware gate passed at 763 versus 719 timely responses. First tokens slowed and strict accuracy remained zero. The cumulative wall-time estimate reached 8.64 CU. Separate CPU checks cover workload transfer, stress, cache precision, drafting and thinking. The 17 follow-up hardware configurations passed tokenizer preflight. The Colab notebook generator embeds their frozen source and keeps execution optional.

## M89–M95 · Transfer and first-token latency

All 17 [T4 transfer trials](../docs/v4_transfer.md) verified and the assignment ended. The cumulative ledger estimate is 9.85 CU. [Latency research](../docs/v4_tail.md) describes 600 development, 560 comparison and 180 extended simulations. The proposed 640-token recovery rule remains offline. The single-seed hardware results apply to the frozen scheduler.

## M96 · Published source references

M26–M95 follow the updated GitHub history through M25. The [revision map](published_revisions.csv) links the original local IDs used in GPU archives to the published commits. Archive manifests and run ledgers retain their measured source IDs for verification. The mapped revisions preserve the implementation and incorporate the earlier documentation corrections on main.
