# ADR 0001: Modular Monolith and vLLM Integration Strategy

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

Headroom is a single-GPU research and benchmarking system for LLM inference scheduling under constrained memory and heterogeneous reasoning workloads. We need both fast, zero-GPU-cost policy exploration and trustworthy validation on real GPU inference hardware (Colab L4/T4).

## Decision

1. **Modular monolith in Python:** Organize `headroom/` into clean subpackages (`engine`, `schedulers`, `simulator`, `workloads`, `metrics`, `profiling`) with typed dataclass interfaces. Avoid distributed infrastructure (Kubernetes, Kafka, Redis, microservices).
2. **Do not reimplement an LLM inference engine:** Use unmodified `vLLM` as the real-GPU baseline.
3. **Strict separation of scheduler mechanisms:** In `headroom/schedulers/base.py`, ordering, admission control, KV reserve, preemption victim selection, and batch construction (chunked prefill vs. decode) are explicit, overrideable methods.
4. **Version-pinned experimental extension for real-GPU policy runs:** When testing custom scheduling policies on real GPUs, integrate at the iteration-level scheduler boundary inside vLLM (not via an external HTTP gateway that only reorders arrivals).

## Consequences

- Zero-cost CPU simulation runs in milliseconds and can be unit-tested in CI.
- Real-GPU baselines remain directly comparable to upstream vLLM behavior.
- Any real-GPU scheduler patch must be isolated and documented against a pinned vLLM version.
