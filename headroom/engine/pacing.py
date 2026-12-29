"""Decode-first, slack-gated and calibrated prefill controllers."""

from __future__ import annotations

import math
from collections import deque
from itertools import chain

from headroom.engine.policy_config import CALIBRATED, GUARDED
from headroom.engine.step_cost import t4_cost
from headroom.engine.telemetry import infer_class_and_slo


def prepare_running(running, policy):
    """Snapshot eligible decoders before native scheduling changes computed counts."""

    def prompt_left(req):
        return req.num_computed_tokens < req.num_prompt_tokens

    if policy in ("paced_decode_first", *GUARDED):
        running.sort(key=prompt_left)
    return [r.request_id for r in running if not prompt_left(r)]


def prompt_deadlines(running, waiting, cached, wall_s):
    """Return remaining prompt work and milliseconds to first token in native order."""
    for req in chain(running, waiting):
        key = req.request_id
        if req.num_output_tokens:
            continue
        tokens = req.num_prompt_tokens - max(req.num_computed_tokens, cached.get(str(key), 0))
        if tokens > 0:
            cls = infer_class_and_slo(str(key))[0]
            target = {"long_context": 2500, "reasoning": 1500, "shared_prefix": 1000}.get(cls, 600)
            yield tokens, target - 1000 * max(0, wall_s - req.arrival_time)


class PaceGuard:
    """Synchronous T4/Qwen3-0.6B controller using only observed service and queue state."""

    prompt_ms = 0.1897

    def __init__(self):
        self._streams = {}
        self.mode = "idle"
        self._errors = deque(maxlen=32)
        self._last = None
        self._now = None
        self.margin_ms = 4.0
        self.extra_tokens = 0

    def _observe(self, now_s, ready):
        if self._now is not None and now_s - self._now > 1:
            self._errors.clear()
            self.margin_ms = 4.0
            self._last = None
        if self._last is None:
            return
        start, predicted, served = self._last
        self._last = None
        dt = 1000 * (now_s - start)
        if dt > 0 and not served.isdisjoint(ready):
            self._errors.append(dt - predicted)
            if len(self._errors) >= 8:
                q = sorted(self._errors)[math.ceil(0.75 * len(self._errors)) - 1]
                self.margin_ms = min(8.0, max(2.0, q))

    def _lookahead(self, prompts, normal, expanded):
        # Compare two sustained chunk sizes for each prompt in service order.
        # Execute only one turn, then refresh the forecast and earned credit.
        total = 0
        for tokens, remaining_ms in prompts:
            total += tokens
            if total <= normal:
                continue
            turns = math.ceil(total / normal)
            finish_ms = turns * (self._fixed + self.margin_ms) + total * self.prompt_ms
            if math.ceil(total / expanded) < turns and finish_ms * 2 >= remaining_ms:
                return expanded
        return normal

    def limit(self, ready, now_s, ceiling, kv_usage, prompts=(), targets_ms=None):
        self._observe(now_s, ready)
        self.extra_tokens = 0
        self._streams = {key: self._streams.get(key, (now_s, 0)) for key in ready}
        self._now = now_s
        self.mode = "idle"
        if not ready:
            return ceiling
        allowance = available = math.inf
        for key, (start, grants) in self._streams.items():
            cls = infer_class_and_slo(str(key))[0]
            target = 60 if cls in ("long_context", "reasoning") else 50
            if targets_ms is not None:
                target = targets_ms[key]
            credit = grants * target - (now_s - start) * 1000
            allowance = min(allowance, target + max(-12, min(30, credit / 4)))
            available = min(available, target + credit)
        # T4 fit in experiments/regression/calibration.csv. The extra work
        # must fit the full next-step allowance of every active stream.
        self._fixed = 6.9314 + 6.0149 + 1.2597 * len(ready) + 6.9307 * kv_usage
        overhead = self._fixed + self.margin_ms
        normal = max(64, int((allowance - overhead) / self.prompt_ms))
        self.mode = "pressure" if kv_usage >= 0.78 else "mixed"
        # Under light traffic spend accumulated credit on the first prompt.
        # Never borrow from a stream that has just started or is in debt.
        light = len(ready) <= 2 and kv_usage < 0.5 and available >= 100
        if light:
            self.mode = "light"
        expanded = min(
            normal + (256 if light else 32),
            int((available - overhead) / self.prompt_ms),
            ceiling - len(ready),
        )
        if expanded > normal:
            if light:
                first = next(iter(prompts), None)
                if first:
                    self.extra_tokens = max(0, min(expanded, first[0]) - normal)
            else:
                self.extra_tokens = self._lookahead(prompts, normal, expanded) - normal
        return min(ceiling, len(ready) + normal + self.extra_tokens)

    def record(self, allocations):
        served = set()
        for key, (start, grants) in self._streams.items():
            if allocations.get(key, 0):
                self._streams[key] = (start, grants + 1)
                served.add(key)
        prompt = sum(n for k, n in allocations.items() if k not in self._streams)
        if prompt and served and len(served) == len(self._streams):
            self._last = (self._now, self._fixed + prompt * self.prompt_ms, served)


class SlackGuard(PaceGuard):
    """V4 option. Charge a projected mixed turn against each stream's accrued time."""

    def __init__(self, cap=640, debt_ms=10.0, release_ms=15.0):
        super().__init__()
        if cap < 1 or debt_ms < 0 or release_ms <= 0:
            raise ValueError("Invalid slack guard settings")
        self.cap = cap
        self.debt_ms = debt_ms
        self.release_ms = release_ms
        self.tight = False

    def limit(self, ready, now_s, ceiling, kv_usage, prompts=(), targets_ms=None):
        # Keep v4's error feedback and grant clock, but make the gate independently.
        super().limit(ready, now_s, ceiling, kv_usage, (), targets_ms)
        work = min(ceiling - len(ready), sum(p for p, _ in prompts))
        if not ready or work <= 0:
            self.tight = False
            self.mode = "idle"
            return ceiling
        projected = self._fixed + self.margin_ms + work * self.prompt_ms
        slack = credit = math.inf
        for key, (start, grants) in self._streams.items():
            target = (
                targets_ms[key]
                if targets_ms is not None
                else 60
                if infer_class_and_slo(str(key))[0] in ("long_context", "reasoning")
                else 50
            )
            earned = grants * target - 1000 * (now_s - start)
            credit = min(credit, earned)
            slack = min(slack, earned + target - projected)
        self.tight = slack < (self.release_ms if self.tight else 0)
        if not self.tight:
            self.mode = "open"
            return ceiling
        self.mode = "recover" if credit < -self.debt_ms else "tight"
        return min(ceiling, len(ready) + (0 if self.mode == "recover" else self.cap))


class CalibratedGuard(PaceGuard):
    """Use the tightest decoder's accrued credit for one synchronous mixed turn."""

    def __init__(self, online=True, fraction=1.0, buffer_ms=0.0):
        super().__init__()
        if not 0 < fraction <= 1 or buffer_ms < 0:
            raise ValueError("Invalid decode credit settings")
        self.fraction = fraction
        self.buffer_ms = buffer_ms
        self.cost = t4_cost()
        self.online = online
        self.margin_ms = 0.0

    def limit(self, ready, now_s, ceiling, kv_usage, prompts=(), targets_ms=None):
        # Only a continuous stream makes the previous grant-to-grant gap meaningful.
        if self._now is not None and now_s - self._now > 1:
            self.margin_ms = 0.0
            self._last = None
        if self._last is not None:
            start, prediction, served = self._last
            dt = (now_s - start) * 1000
            if 0 < dt <= 1000 and not served.isdisjoint(ready):
                error = min(35.0, max(-12.0, dt - prediction))
                self.margin_ms += 0.2 * (error - self.margin_ms)
            self._last = None
        self._now = now_s
        self._streams = {key: self._streams.get(key, (now_s, 0)) for key in ready}
        self._usage = kv_usage
        self.mode = "idle"
        if not ready:
            return ceiling
        maximum = min(ceiling - len(ready), sum(n for n, _ in prompts))
        if maximum <= 0:
            return ceiling
        allowance = math.inf
        for key, (start, grants) in self._streams.items():
            if targets_ms is not None:
                target = targets_ms[key]
            else:
                category = infer_class_and_slo(str(key))[0]
                target = 60 if category in ("long_context", "reasoning") else 50
            credit = grants * target - (now_s - start) * 1000
            allowance = min(
                allowance, target + min(credit * self.fraction, 2 * target) - self.buffer_ms
            )
        chunk = self.cost.budget(allowance - self.margin_ms, len(ready), kv_usage, maximum)
        self.mode = "mixed" if chunk else "recover"
        return len(ready) + chunk

    def record(self, allocations):
        served = set()
        for key, (start, grants) in self._streams.items():
            if allocations.get(key, 0):
                self._streams[key] = (start, grants + 1)
                served.add(key)
        prompt = sum(n for k, n in allocations.items() if k not in self._streams)
        if self.online and prompt and served and len(served) == len(self._streams):
            self._last = (self._now, self.cost.predict(prompt, len(served), self._usage), served)


def guard_for(policy):
    if policy in CALIBRATED:
        return CalibratedGuard(online=policy != "guarded_v4_table")
    return SlackGuard(560, 25) if policy == "guarded_v4_slack" else PaceGuard()


def paced_limit(running, telemetry, ceiling):
    """Reserve one slot per live decode and approximate residual prefill time."""
    targets = [
        0.06 if infer_class_and_slo(str(r.request_id))[0] in ("reasoning", "long_context") else 0.05
        for r in running
        if r.num_computed_tokens >= r.num_prompt_tokens
    ]
    if not targets:
        return ceiling
    slack = min(targets) - 1 / telemetry.ewma_decode_tok_s
    return min(ceiling, len(targets) + max(1, int(slack * telemetry.ewma_prefill_tok_s)))
