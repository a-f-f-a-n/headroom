"""Experimental v4 pacing. Use an independent device/model probe before serving."""

from collections import defaultdict, deque
from statistics import median

from headroom.engine.inflight import InflightGuard
from headroom.engine.step_cost import StepCost, nearest

MODES = ("profile", "direct", "feedback", "deadline", "tiles", "full")


class PhaseCost(StepCost):
    def __init__(self, table, feedback=False, tiles=False):
        super().__init__(table)
        self.decode = {int(k): v for k, v in table["decode"].items()}
        self.prefill = {int(k): v[0][1] for k, v in table["prefill"].items()}
        self.counts = sorted(self.decode)
        self.sizes = sorted(self.prefill)
        self.feedback = feedback
        self.tiles = tiles
        self.errors = defaultdict(lambda: deque(maxlen=32))
        self.scale = {}

    def prior(self, prompt, decoders, occupancy):
        if not prompt:
            samples = self.decode[self.counts[nearest(self.counts, decoders)]]
            return min(samples, key=lambda p: abs(p[0] - occupancy))[1]
        if decoders:
            return super().predict(prompt, decoders, occupancy)
        for lo, hi in zip(self.sizes, self.sizes[1:], strict=False):
            if lo <= prompt <= hi:
                return self.prefill[lo] + (self.prefill[hi] - self.prefill[lo]) * (prompt - lo) / (
                    hi - lo
                )
        return super().predict(prompt, 1, occupancy)

    @staticmethod
    def phase(prompt, decoders):
        return "decode" if not prompt else "mixed" if decoders else "prefill"

    def predict(self, prompt, decoders, occupancy):
        return self.prior(prompt, decoders, occupancy) * self.scale.get(
            self.phase(prompt, decoders), 1.0
        )

    def observe(self, phase, prior, elapsed):
        if not self.feedback or not 0 < elapsed < 1000:
            return
        history = self.errors[phase]
        history.append(elapsed / prior)
        if len(history) >= 8:
            self.scale[phase] = max(0.75, min(1.5, median(history)))

    def budget(self, ms, decoders, occupancy, maximum):
        # Mixed costs are monotone for positive tokens. Zero has a separate prior.
        n = super().budget(ms, decoders, occupancy, maximum)
        if not self.tiles or n == maximum or n < 32:
            return n
        choices = [t for t in (32, 64, 128, 256, 512, 1024, 2048) if t <= n]
        return max(choices, key=lambda t: t / self.predict(t, decoders, occupancy))


class PhaseGuard(InflightGuard):
    def __init__(self, table, variant):
        super().__init__()
        if variant not in MODES:
            raise ValueError("Unknown v4 phase variant")
        self.variant = variant
        self.profile = True
        self.cost = (
            StepCost(table)
            if variant == "profile"
            else PhaseCost(table, variant in ("feedback", "full"), variant in ("tiles", "full"))
        )
        self.details = {}
        self.last_completion = 0.0
        self.sequence = 0
        self.decision = {}

    def limit(self, ready, now_s, ceiling, kv_usage, prompts=(), targets_ms=None):
        prompts = list(prompts)
        remaining = min((ms for n, ms in prompts if n > 0), default=None)
        self.urgent = (
            remaining is not None and remaining <= 150 and self.variant in ("deadline", "full")
        )
        result = super().limit(ready, now_s, ceiling, kv_usage, prompts, targets_ms)
        self.decision = dict(
            urgent=self.urgent,
            prompt_remaining_ms=remaining,
            grant=result - len(ready),
            backlog_ms=self.buffer_ms,
        )
        return result

    def credit_limit(self, credit, target):
        # Only spend credit already earned. Keep a reserve for nonurgent prompts.
        return min(credit, (3 if self.urgent else 2) * target)

    def dispatch(self, batch, allocations, now):
        if not allocations:
            return
        d = sum(k in self._streams for k in allocations)
        p = sum(n for k, n in allocations.items() if k not in self._streams)
        phase = PhaseCost.phase(p, d)
        prior = (
            self.cost.prior(p, d, self._usage)
            if isinstance(self.cost, PhaseCost)
            else self.cost.predict(p, max(1, d), self._usage)
        )
        super().dispatch(batch, allocations, now)
        self.sequence += 1
        self.details[batch] = dict(
            sequence=self.sequence,
            issued_s=now,
            phase=phase,
            prior_ms=prior,
            predicted_ms=self._batches[batch][1] * 1000,
            projected_s=self.pending[batch],
            **self.decision,
        )

    def retire(self, batch, now):
        if batch not in self.pending:
            return
        info = self.details.pop(batch)
        elapsed = (now - max(self.last_completion, info["issued_s"])) * 1000
        if next(iter(self.pending)) == batch and isinstance(self.cost, PhaseCost):
            self.cost.observe(info["phase"], info["prior_ms"], elapsed)
        self.last_completion = now
        super().retire(batch, now)
        return dict(**info, completed_s=now, service_proxy_ms=elapsed)
