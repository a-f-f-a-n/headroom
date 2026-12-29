# Initial GPU ledger · M0–M12

> Historical record. See the [study index](../docs/history.md) for later work.

Early Colab runs and simulation experiments are recorded here and in [`ledger.jsonl`](ledger.jsonl).

## Budget Rules

- Initial verified balance: `199.76` compute units (2026-12-25)
- Reserved floor: `>= 40.00` compute units
- Phase 1A (environment validation & smoke test): `<= 5.00` compute units
- Phase 1B (initial vLLM baseline benchmarking): `<= 15.00` compute units
- Allowed default GPUs: `L4` (preferred), `T4` (fallback). Approval required for `A100` / `H100`.

## Ledger Table

| ID | Date (UTC) | Env / GPU | Model | Config | Duration | Est. CU | Measured CU | Balance After | Git Commit | Outcome | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exp-001-l4-smoke | 2026-12-25T07:21Z | Colab L4 | N/A (env check) | `scripts/colab_smoke_test.py` | ~195s retry | 0.00 | 0.00 | 199.76 | `2d3d859` | HTTP 503 | L4 capacity temporarily unavailable |
| exp-002-t4-smoke | 2026-12-25T07:25Z | Colab Tesla T4 (15 GiB) | N/A (env check) | `scripts/colab_smoke_test.py` | ~25s (5.59s exec) | ~0.01 | 0.00 | 199.76 | `2d3d859` | PASS | Python 3.13.18, PyTorch 2.14.1+cu130, vLLM not preinstalled |
| exp-003-t4-vllm-qwen3-0.6b | 2026-12-25T07:28Z | Colab Tesla T4 (1.32 CU/hr) | `Qwen/Qwen3-0.6B` | `vLLM 0.35.0`, 24 prompts, 1.5 rps | ~310s total (14.51s bench) | ~0.11 | **0.03** | **199.73** | `a130535` | PASS | 339.34 tok/s, TTFT p50 36.3ms / p95 1.35s, TPOT 9.63ms, GPU util 81.7% mean, peak VRAM 11.65 GiB |
| exp-004-t4-m5-suite | 2026-12-25T07:50Z–08:03Z | Colab Tesla T4 (1.32 CU/hr) | `Qwen/Qwen3-0.6B` & `1.7B` | M5-A cal 0.6B, M5-B cal 1.7B, M5-C 1.7B baseline, M5-D constrained-KV `fcfs_instrumented` vs `headroom_adaptive` (`460 MB` = 62 blocks) | ~750s (~12.5m) | ~0.27 | **0.20** | **199.53** | `b02d118`→`2122f42` | PASS | 0.6B cal TTFT p50 60.5ms / TPOT 9.8ms; 1.7B base 258.7 tok/s; M5-D real preemptions: fcfs=7, headroom=9 (TTFT p50 1.28s→0.44s, discovered `lng-0008` 4x thrash & `-<8-hex>` trace ID suffix) |
| exp-005-t4-m6-matrix | 2026-12-25T08:06Z–08:49Z | Colab Tesla T4 (1.32 CU/hr) | `Qwen/Qwen3-0.6B` & `1.7B` | 27 controlled runs: W1 (`mc` 0.6B, 2 seeds), W2 (`bursty` 0.6B, 2 seeds), W3 (`shared_prefix`), W4 (`low_load`), W5 (`mc` 1.7B); `460 MB` KV on tight workloads | ~2,600s (~43m) | ~0.95 | **0.97** | **198.56** | `2122f42` | PASS (27/27) | Settled balance after teardown (`0.86` immediate + `0.11` delayed tick). Total GPU spend M1–M6 = `1.20 CU`; W1 preempts: fcfs `19.5`→nested_wait `14.0`→headroom `11.5`; W2 s42: fcfs `28`→headroom `7` (−75%); W5 1.7B: nested_wait `54.2%` SLO / `96.2` goodput / `7` preempts vs fcfs `45.8%` / `63.2` / `15` vs headroom `33.3%` / `45.8` / `12` |
| exp-006-t4-m9-roofline-v2 | 2026-12-25T16:40Z–16:56Z | Colab Tesla T4 (1.32 CU/hr) | `Qwen/Qwen3-0.6B` & `1.7B` | Offloading API inspection + 18-pt roofline decode sweeps (0.6B & 1.7B, B∈{1..32}, L∈{128,512,1024}) + 4 runs (`fcfs` fixed-cache, `v2` W1 s42/s43, `v2` W5 s42) | ~990s (~16.5m) | ~0.36 | **0.32** | **198.24** | `5b23472` | PASS | Roofline replay cut 27-run throughput error `75.38%→19.81%` (E2E p50 MAE `181.9s→17.9s`); `cached_tokens` bug fixed (`0.000` on W1 unseen); `v2` improved W5 1.7B `33.3%→45.8%` SLO (`45.8→63.1` goodput, `0/24` diff) and W1 s43 `56.3%→62.5%` SLO, still trailing `nested_wait` (`54.2%` W5, `73.4%` W1 mean) |
| exp-007-t4-m10-suite | 2026-12-25T17:01Z–17:39Z | Colab Tesla T4 (1.32 CU/hr, L4=503) | `Qwen/Qwen3-0.6B`, `1.7B`, `4B` | M10-A diverse zero-cache (6 runs), M10-B PCIe D2H+H2D + prefill curves + 2 native offload runs, M10-C `regime_shift` 0.6B (3 runs), M10-D `Qwen3-4B` natural 512-block KV pool (3 runs, no cap) | ~2,260s (~37.7m) | ~0.83 | **0.84** | **197.40** | `e26a32a` | PASS | Settled (`0.73` immediate + `0.11` delayed tick); total M1–M12 GPU spend = `2.36 CU`. M10-A all `cache_hit=0.000` (`nested_wait` `85.7%` vs `v2` `82.1%` vs `fcfs` `75.0%`); M10-B PCIe RT beats prefill at every L (`37.8×` at L=4096 0.6B); M10-C `v2` & `nested_wait` hit `91.7%` vs `fcfs` `69.4%` (P3 `8%→83-92%`); M10-D `Qwen3-4B` (`0/20` diff): `v2` cut interactive TTFT med `21.06s→3.08s` (`6.8×`) & reasoning `18.28s→4.34s` (`4.2×`), preempts `2→1`, highest `68.1 tok/s` |
