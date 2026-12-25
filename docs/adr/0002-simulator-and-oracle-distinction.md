# ADR 0002: Simulator Fidelity and Oracle Isolation

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

LLM scheduling papers often compare non-clairvoyant schedulers against oracle policies that know future output lengths, and simulation results are easily confused with real hardware measurements.

## Decision

1. **Explicit provenance flag:** Every `RequestRecord` and `AggregateMetrics` carries `is_simulated: bool`. Charts automatically append `(SIMULATED)` or `(REAL GPU)` to titles.
2. **Hard API boundary against future-length leakage:** `RequestView` exposes `oracle_target_output_tokens` and `oracle_reasoning_tokens` as `None` unless the policy explicitly declares `oracle = True`. Unit tests enforce this invariant.
3. **Linear white-box calibration:** The simulator's iteration time model (`step_overhead_s`, `prefill_ms_per_token`, `decode_ms_per_token`, KV attention term, P/D interference term) is calibrated from real GPU baseline records via `headroom.simulator.calibration`.

## Consequences

- Non-oracle policies can never accidentally cheat during simulation.
- Oracle baselines (`sjf_oracle`, `srpt_oracle`) cleanly quantify the cost of output-length uncertainty.
- Calibrated simulations are always labeled honestly alongside real GPU measurements.
