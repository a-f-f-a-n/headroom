from types import SimpleNamespace

import pytest

from benchmarks.analysis.stream_audit import stream


def test_late_prefix_can_recover_and_chunk_boundaries_stay_observed():
    row = SimpleNamespace(
        output_tokens=4, tpot_slo_s=0.05, metadata={"stream_chunks": [[1, 0], [2, 0.12], [4, 0.14]]}
    )
    s = stream(row)
    assert s["late_by_ms"] == pytest.approx(70)
    assert s["grouped"] and s["exceeds_2x"] and not s["exceeds_4x"]
    assert s["max_gap_ms"] == pytest.approx(120)
    row.metadata["stream_chunks"][1][1] = 0.17
    with pytest.raises(ValueError):
        stream(row)
