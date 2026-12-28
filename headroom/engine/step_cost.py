"""Synchronous T4/Qwen3-0.6B mixed-step cost in milliseconds."""

import json
from bisect import bisect_left
from functools import cache
from pathlib import Path


def nearest(values, x):
    i = bisect_left(values, x)
    if i == 0 or (i < len(values) and values[i] - x < x - values[i - 1]):
        return i
    return i - 1


class StepCost:
    def __init__(self, table):
        self.stride = table["stride"]
        self.decoders = table["decoders"]
        self.fill = table["fill"]
        self.costs = table["costs"]

    def predict(self, prompt, decoders, occupancy):
        row = nearest(self.decoders, decoders) * len(self.fill) + nearest(self.fill, occupancy)
        curve = self.costs[row]
        i = min(prompt // self.stride, len(curve) - 1)
        # Outside calibration support charge extra work instead of clipping cost.
        slope = (curve[i + 1] - curve[i]) / self.stride if i + 1 < len(curve) else 0.25
        return (
            curve[i]
            + (prompt - i * self.stride) * slope
            + max(0, decoders - self.decoders[-1]) * 1.26
        )

    def budget(self, ms, decoders, occupancy, maximum):
        lo, hi = 0, maximum
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.predict(mid, decoders, occupancy) <= ms:
                lo = mid
            else:
                hi = mid - 1
        return lo


@cache
def t4_cost():
    return StepCost(json.loads(Path(__file__).with_name("t4_mixed.json").read_text()))
