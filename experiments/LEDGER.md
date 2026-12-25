# Experiment Ledger

All real-GPU (Google Colab) and major reproducible simulation experiments are recorded here and in [`ledger.jsonl`](ledger.jsonl).

## Budget Rules

- Initial verified balance: `199.76` compute units (2026-12-25)
- Reserved floor: `>= 40.00` compute units
- Phase 1A (environment validation & smoke test): `<= 5.00` compute units
- Phase 1B (initial vLLM baseline benchmarking): `<= 15.00` compute units
- Allowed default GPUs: `L4` (preferred), `T4` (fallback). Approval required for `A100` / `H100`.

## Ledger Table

| ID | Date (UTC) | Env / GPU | Model | Config | Duration | Est. CU | Measured CU | Balance After | Git Commit | Outcome | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
