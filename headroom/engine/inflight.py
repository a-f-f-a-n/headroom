"""Virtual GPU queue for overlap. Completion callbacks retire actual batches."""

import json
import os
from pathlib import Path

from headroom.engine.pacing import CalibratedGuard
from headroom.engine.step_cost import StepCost


class InflightGuard(CalibratedGuard):
    def __init__(self):
        super().__init__(online=False)
        self.profile = os.getenv("HEADROOM_STEP_PROFILE")
        if self.profile:
            self.cost = StepCost(json.loads(Path(self.profile).read_text()))
        self.pending = {}
        self._batches = {}

    def limit(self, ready, now_s, ceiling, kv_usage, prompts=(), targets_ms=None):
        # A grant earns one token interval, but the work ahead must be paid
        # before the next grant can reach the client. Never learn from enqueue gaps.
        self.buffer_ms = max(0.0, max(self.pending.values(), default=now_s) - now_s) * 1000
        return super().limit(ready, now_s, ceiling, kv_usage, prompts, targets_ms)

    def dispatch(self, batch, allocations, now):
        if not allocations:
            return
        decoders = sum(k in self._streams for k in allocations)
        prompt = sum(v for k, v in allocations.items() if k not in self._streams)
        if prompt:
            ms = self.cost.predict(prompt, max(1, decoders), self._usage)
        elif self.profile:
            ms = self.cost.predict(0, decoders, self._usage)
        else:
            ms = 7 + 1.26 * decoders + 6.93 * self._usage
        start = max(now, max(self.pending.values(), default=now))
        self.pending[batch] = start + ms / 1000
        self._batches[batch] = (now, ms / 1000)

    def retire(self, batch, now):
        # A real completion supersedes the projected finish of the FIFO head.
        # Without this correction, even a small per-step overestimate can
        # accumulate across thousands of turns with only one batch outstanding.
        if batch not in self.pending:
            return
        del self.pending[batch]
        del self._batches[batch]
        finish = now
        for key, (issued, duration) in self._batches.items():
            finish = max(finish, issued) + duration
            self.pending[key] = finish
