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
| exp-001-l4-smoke | 2026-12-25T07:21Z | Colab L4 | N/A (env check) | `scripts/colab_smoke_test.py` | ~195s retry | 0.00 | 0.00 | 199.76 | `71db1a0` | HTTP 503 | L4 capacity temporarily unavailable |
| exp-002-t4-smoke | 2026-12-25T07:25Z | Colab Tesla T4 (15 GiB) | N/A (env check) | `scripts/colab_smoke_test.py` | ~25s (5.59s exec) | ~0.01 | 0.00 | 199.76 | `71db1a0` | PASS | Python 3.13.18, PyTorch 2.14.1+cu130, vLLM not preinstalled |
| exp-003-t4-vllm-qwen3-0.6b | 2026-12-25T07:28Z | Colab Tesla T4 (1.32 CU/hr) | `Qwen/Qwen3-0.6B` | `vLLM 0.35.0`, 24 prompts, 1.5 rps | ~310s total (14.51s bench) | ~0.11 | **0.03** | **199.73** | `f56efdf` | PASS | 339.34 tok/s, TTFT p50 36.3ms / p95 1.35s, TPOT 9.63ms, GPU util 81.7% mean, peak VRAM 11.65 GiB |
