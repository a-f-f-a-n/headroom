"""Virtual GPU queue for overlap. Completion callbacks retire actual batches."""

from headroom.engine.vllm_scheduler import CalibratedGuard


class InflightGuard(CalibratedGuard):
    def __init__(self):
        super().__init__(online=False)
        self.pending = {}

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
        else:
            ms = 7 + 1.26 * decoders + 6.93 * self._usage
        start = max(now, max(self.pending.values(), default=now))
        self.pending[batch] = start + ms / 1000

    def retire(self, batch):
        self.pending.pop(batch, None)
