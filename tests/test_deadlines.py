from dataclasses import replace

from benchmarks.analysis.deadlines import summarize
from headroom.types import RequestRecord


def test_sole_miss_needs_complete_answer_and_all_other_checks():
    row = RequestRecord(
        "a",
        "interactive",
        0,
        10,
        0,
        2,
        0,
        0,
        0.1,
        0.1,
        0.3,
        metadata={"stream_chunks": [[1, 0.1], [2, 0.3]], "finish_reason": "stop"},
    )
    summary = summarize(
        [
            row,
            replace(row, ttft_slo_s=0.01),
            replace(row, status="failed"),
            replace(row, tpot_slo_s=0.3),
        ]
    )
    assert summary["only_tpot"] == 1
    assert summary["tpot_miss"] == 2
    assert summary["hits"] == 1
    assert summary["completed"] == 3
    assert summarize([replace(row, status="failed")])["tpot_median_s"] is None
