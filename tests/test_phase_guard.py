import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from benchmarks.campaign import plan
from benchmarks.phase_profile import build
from headroom.engine.phase_guard import MODES, PhaseCost, PhaseGuard


@pytest.fixture
def table():
    return json.loads(Path("headroom/engine/t4_phase.json").read_text())


def test_rebuild(table):
    with ZipFile("results/gpu_ladder/artifacts.zip") as z:
        assert (
            build(z.read("probe/mixed.csv").decode(), map(json.loads, z.open("probe/trace.jsonl")))
            == table
        )
    cost = PhaseCost(table)
    assert cost.predict(0, 1, 0.01) < cost.predict(0, 1, 0.5)
    assert cost.predict(128, 0, 0) == table["prefill"]["128"][0][1]
    assert cost.predict(128, 1, 0) != cost.predict(128, 0, 0)


@pytest.mark.parametrize("mode", MODES)
def test_fifo(table, mode):
    g = PhaseGuard(table, mode)
    for i in range(2):
        g.limit(["a"], i * 0.001, 2048, 0.1, [(500, 400)])
        g.record({"a": 1})
        g.dispatch(i, {"a": 1}, i * 0.001)
    assert g.retire(0, 0.012)["service_proxy_ms"] == 12
    assert g.retire(1, 0.023)["service_proxy_ms"] == pytest.approx(11)
    assert not g.details and not g.pending
    assert g.retire(1, 0.024) is None


def test_deadline_and_negative_credit(table):
    g = PhaseGuard(table, "deadline")
    g.limit(["a"], 0, 2048, 0.1)
    g._streams["a"] = (0, 6)
    normal = g.limit(["a"], 0.05, 2048, 0.1, [(2048, 200)])
    assert g.limit(["a"], 0.05, 2048, 0.1, [(2048, 100)]) > normal
    assert g.limit(["a"], 1, 2048, 0.1, [(2048, 10)]) == 1


def test_feedback_and_tiles(table):
    cost = PhaseCost(table, True, True)
    for _ in range(8):
        cost.observe("decode", 10, 50)
        cost.observe("mixed", 10, 1)
    assert cost.scale == {"decode": 1.5, "mixed": 0.75}
    for ms in (0, 10, 30, 45, 60, 150):
        n = cost.budget(ms, 3, 0.1, 2048)
        assert n < 32 or n & (n - 1) == 0
        assert not n or cost.predict(n, 3, 0.1) <= ms


def test_groups():
    jobs = plan("phase_t4")
    assert len(jobs) == 24
    for seed in (1801, 1802, 1803):
        group = [j for j in jobs.values() if j["seed"] == seed]
        assert len(group) == 8 and sum(j["policy"] == "fcfs" for j in group) == 1
        assert {j.get("phase_variant") for j in group} == {None, *MODES}


def test_summary_requires_matched_comparisons():
    from benchmarks.reports.phase_t4 import ASYNC, BASE, METRICS, summary

    rows = [
        dict.fromkeys(METRICS, 0)
        | dict(
            policy=variant,
            seed=seed,
            hits=95 if variant == BASE else 96,
            n=96,
            failed=0,
            length_stops=0,
            parsed=90,
            raw=0,
            growth=0,
            spill=False,
            ttft_missing=0,
            ttft=350 if variant == ASYNC else 250,
        )
        for variant in (BASE, ASYNC, *MODES)
        for seed in (1801, 1802, 1803)
    ]
    data = summary(rows[::-1])
    assert data["totals"]["full"]["passed"]
    assert not data["totals"][ASYNC]["passed"]
    assert not data["totals"][BASE]["passed"]
    assert data["contrasts"][f"full minus {BASE}"]["hits"]["deltas"] == [1, 1, 1]
    with pytest.raises(ValueError, match="matched"):
        summary(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        summary(rows + rows[:1])
