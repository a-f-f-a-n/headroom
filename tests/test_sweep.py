import pytest

from benchmarks.reports.frontier import frontier, paired
from benchmarks.simulation.sweep import run


def test_dominance_and_interval():
    assert frontier([(1, 2), (2, 2), (1, 1), (1, 3)]) == [(1, 1), (2, 2)]
    assert paired([-1] * 5) == [-1, -1]


def test_replay():
    r = run((1, 384, 0.25, "fcfs"))
    assert r["n"] == 40
    assert r["goodput"] <= r["completed"]
    assert r["offered"] > 0
    assert 0 <= r["peak_kv"] <= 1
    assert r["ttfat95"] == pytest.approx(r["ttft95"])
