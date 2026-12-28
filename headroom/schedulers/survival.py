"""Discrete Kaplan-Meier restricted mean residual lifetime, precomputed by class."""

from collections import defaultdict

import numpy as np


def residual_table(observations):
    """At g, sum S(k) for k=g..tau-1 and divide by S(g), S(g)=P(L>g).

    tau is the last observed follow-up in this training group. Events at a length
    precede censoring at that length. Return one token outside observed support
    for an active decoder rather than extrapolating an unidentified tail.
    """
    if not observations or any(n < 1 for n, _ in observations):
        raise ValueError("Expected positive observed lengths")
    lengths = np.array([n for n, _ in observations], dtype=int)
    events = np.array([not censored for _, censored in observations])
    at_risk = np.cumsum(np.bincount(lengths)[::-1])[::-1]
    ended = np.bincount(lengths, weights=events)
    survival = np.cumprod(1 - ended / at_risk)[:-1]
    area = np.cumsum(survival[::-1])[::-1]
    return np.divide(area, survival, out=np.ones_like(area), where=survival > 0)


class SurvivalEstimator:
    """O(1) remaining-token lookup. No test lengths or censor flags at inference."""

    def __init__(self, rows):
        by_class = defaultdict(list)
        all_rows = []
        for r in rows:
            pair = (r["output_tokens"], r["censored"])
            by_class[r["workload_class"]].append(pair)
            all_rows.append(pair)
        self.fallback = residual_table(all_rows)
        self.tables = {k: residual_table(v) for k, v in by_class.items()}

    def remaining(self, category, generated):
        if generated < 0:
            raise ValueError("Negative generated count")
        table = self.tables.get(category, self.fallback)
        return float(table[generated]) if generated < len(table) else 1.0

    def predict_for_view(self, req):
        # AdaptiveV2 accepts total output, then subtracts generated once.
        return req.generated_tokens + self.remaining(req.workload_class, req.generated_tokens)
