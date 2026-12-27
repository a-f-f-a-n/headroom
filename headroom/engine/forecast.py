"""Online v4 forecasts. Only completions and live request information are inputs."""

from bisect import bisect_right
from collections import defaultdict, deque
from math import ceil


class GrowthForecast:
    def __init__(self):
        self._ordered = {}
        self.history = defaultdict(lambda: deque(maxlen=64))

    def observe(self, category, length):
        if length > 0:
            self.history[category].append(length)
            self._ordered.pop(category, None)

    def remaining(self, category, generated):
        # Conditional tail prevents treating an unusually long answer as nearly finished.
        if category not in self._ordered:
            self._ordered[category] = sorted(self.history[category])
        samples = self._ordered[category]
        start = bisect_right(samples, generated)
        count = len(samples) - start
        if count >= 4:
            return samples[start + ceil(0.75 * count) - 1] - generated
        prior = {"reasoning": 512, "long_context": 256, "shared_prefix": 96}.get(category, 64)
        return max(32, prior - generated, generated // 2)

    def growth(self, category, generated, prompt, resident, block_size):
        horizon = min(64 if category == "reasoning" else 128, self.remaining(category, generated))
        return max(0, ceil((prompt + generated + horizon) / block_size) - resident)


def release_cost(blocks, computed, cached, remaining, repeats, thinking):
    """Higher means cheaper to evict. Protect work about to release its own cache."""
    replay = max(0, computed - cached)
    return blocks / (
        (1 + replay / 128)
        * (1 + repeats) ** 2
        * (1 + 64 / max(1, remaining))
        * (2 if thinking else 1)
    )
