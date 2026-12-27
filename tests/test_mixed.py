from collections import Counter

import pytest

from benchmarks.mixed import CLASSES, MIXES, run, workload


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
