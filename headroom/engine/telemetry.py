"""Per-engine observations and per-request service targets."""

from __future__ import annotations

from headroom.engine.forecast import GrowthForecast
from headroom.engine.service import INTERACTIVE, ServiceTargets


class OnlineEngineTelemetry:
    """Online, non-oracle EWMA estimates of engine speed, output lengths, and thrash pressure."""

    def __init__(
        self,
        ewma_decode_tok_s: float = 60.0,
        ewma_prefill_tok_s: float = 3500.0,
        decode_alpha: float = 0.10,
        prefill_alpha: float = 0.15,
        output_alpha: float = 0.25,
    ) -> None:
        self.ewma_decode_tok_s = float(ewma_decode_tok_s)
        self.ewma_prefill_tok_s = float(ewma_prefill_tok_s)
        self.decode_alpha = float(decode_alpha)
        self.prefill_alpha = float(prefill_alpha)
        self.output_alpha = float(output_alpha)
        self.class_output_ewma: dict[str, float] = {
            "interactive": 64.0,
            "reasoning": 450.0,
            "shared_prefix": 64.0,
            "long_context": 220.0,
        }
        self.preempt_pressure: float = 0.0
        self.steps_observed: int = 0
        self.forecast = GrowthForecast()

        self.blocked_for_age = False
        self.targets: dict[str, ServiceTargets] = {}

    def service(self, request_id):
        return self.targets.get(str(request_id), INTERACTIVE)

    def decode_targets_ms(self, ready):
        return {k: 1000 * self.service(k).tpot_slo_s for k in ready}

    def observe_step(
        self,
        dt_s: float,
        num_prefill_tokens: int,
        num_decode_reqs: int,
        num_preemptions: int = 0,
    ) -> None:
        """Update live per-request decode speed, prefill speed, and preemption pressure."""
        self.preempt_pressure *= 0.985
        if num_preemptions > 0:
            self.preempt_pressure = min(3.0, self.preempt_pressure + float(num_preemptions))

        if dt_s <= 1e-4 or dt_s > 5.0:
            return
        self.steps_observed += 1

        # Pure-decode steps give clean per-request effective decode throughput (1 / step_dt).
        if num_decode_reqs > 0 and num_prefill_tokens == 0:
            inst_decode = max(5.0, min(250.0, 1.0 / dt_s))
            self.ewma_decode_tok_s = (
                1.0 - self.decode_alpha
            ) * self.ewma_decode_tok_s + self.decode_alpha * inst_decode
        elif num_prefill_tokens >= 64:
            # Prefill-dominated or mixed step: update prefill speed estimate conservatively.
            est_decode_overhead = 0.0
            if num_decode_reqs > 0:
                est_decode_overhead = min(0.5 * dt_s, 1.0 / max(5.0, self.ewma_decode_tok_s))
            eff_prefill_dt = max(1e-4, dt_s - est_decode_overhead)
            inst_prefill = max(500.0, min(25000.0, num_prefill_tokens / eff_prefill_dt))
            self.ewma_prefill_tok_s = (
                1.0 - self.prefill_alpha
            ) * self.ewma_prefill_tok_s + self.prefill_alpha * inst_prefill

    def observe_completion(self, request_id: str, output_tokens: int) -> None:
        """Update per-class output-length EWMA after a request completes."""
        if output_tokens <= 0:
            return
        wclass = self.service(request_id).workload_class
        self.forecast.observe(wclass, output_tokens)
        prev = self.class_output_ewma.get(wclass, float(output_tokens))
        self.class_output_ewma[wclass] = (
            1.0 - self.output_alpha
        ) * prev + self.output_alpha * float(output_tokens)

    def estimate_remaining_output(self, request_id: str, generated_tokens: int) -> float:
        wclass = self.service(request_id).workload_class
        prior = self.class_output_ewma.get(wclass, 128.0)
        if generated_tokens >= prior:
            return float(max(32.0, 0.5 * generated_tokens))
        return float(max(8.0, prior - generated_tokens))


def infer_class_and_slo(request_id: str) -> tuple[str, float]:
    """Compatibility for historical standalone policy probes without telemetry."""
    if request_id.startswith("int-"):
        return ("interactive", 5.0)
    if request_id.startswith("rea-"):
        return ("reasoning", 28.0)
    if request_id.startswith("pfx-"):
        return ("shared_prefix", 7.0)
    if request_id.startswith("lng-"):
        return ("long_context", 22.0)
    return ("interactive", 10.0)


def class_and_slo(request_id, telemetry):
    if telemetry is None:
        return INTERACTIVE.workload_class, INTERACTIVE.e2e_slo_s
    targets = telemetry.service(request_id)
    return targets.workload_class, targets.e2e_slo_s
