# Research progress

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
