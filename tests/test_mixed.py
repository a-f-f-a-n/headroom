from collections import Counter

import pytest

from benchmarks.simulation.mixed import CLASSES, MIXES, run, workload


def test_design():
    balanced = workload(301, "balanced", 1)
    for mix in MIXES:
        rows = workload(301, mix, 4)
        assert rows == workload(301, mix, 4)
        assert [r.arrival_time_s * 4 for r in rows] == [r.arrival_time_s for r in balanced]
        counts = Counter(r.workload_class for r in rows)
        if mix in CLASSES:
            assert counts[mix] == 24 and min(counts.values()) == 3
        else:
            assert set(counts.values()) == {10}
            for cls in CLASSES:

                def sizes(items, cls=cls):
                    return [
                        (r.prompt_tokens, r.target_output_tokens, r.reasoning_tokens)
                        for r in items
                        if r.workload_class == cls
                    ]

                assert sizes(rows) == sizes(balanced)
    for i, cls in enumerate(CLASSES):
        assert sum(r.workload_class == cls for r in rows[10 * i : 10 * i + 10]) == 8


def test_class_accounting():
    all_rows, *groups = run((301, "interactive", 4, 64, "fcfs"))
    for key in ("hits", "goodput", "n", "failed", "wait10", "recomputed", "preemptions"):
        assert all_rows[key] == pytest.approx(sum(r[key] for r in groups))
    assert all_rows["worst"] == min(r["attainment"] for r in groups)


def test_protect_decode():
    from benchmarks.simulation.mixed import policy_for
    from headroom.simulator.engine import _SimRequest
    from headroom.types import EngineState, RequestPhase

    a, b, c = [_SimRequest(s).to_view(64, False) for s in workload(401, "balanced", 1)[:3]]
    state = EngineState(10, 192, 8, 64, 32, 2048, False, [b, c], [a], [])
    a.phase = RequestPhase.ANSWERING
    a.prefilled_tokens = a.prompt_tokens
    a.tpot_slo_s = 0.001
    policy = policy_for("adaptive_v3")
    batch = policy.build_batch(state)
    assert batch.decode_ids == [a.request_id]
    assert sum(batch.prefill_chunks.values()) == 1
    assert batch.admit_ids == list(batch.prefill_chunks)
    a.tpot_slo_s = 0.05
    assert sum(policy.build_batch(state).prefill_chunks.values()) <= 116
    state.running.clear()
    assert policy.build_batch(state) == policy_for("elastic").build_batch(state)


def test_paired_interval():
    import numpy as np

    from benchmarks.reports.mixed_report import interval

    low, high = interval(np.array([[1, -2]] * 5))
    assert list(low) == list(high) == [1, -2]
