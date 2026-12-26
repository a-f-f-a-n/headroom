from dataclasses import replace

import pytest

from headroom.engine.vllm_runner import _ingest_trace, answer_boundary
from headroom.metrics.collector import compute_metrics, is_slo_met
from headroom.types import RequestRecord

record = RequestRecord(
    "r",
    "reasoning",
    0,
    10,
    0,
    3,
    1,
    0,
    0.25,
    0.5,
    0.75,
    ttft_slo_s=0.25,
    ttfat_slo_s=0.5,
    tpot_slo_s=0.25,
    e2e_slo_s=0.75,
    metadata=dict(enable_thinking=True, completed_thinking=True, finish_reason="stop"),
)


@pytest.mark.parametrize(
    "change",
    [
        dict(ttft_slo_s=0.24),
        dict(ttfat_slo_s=0.49),
        dict(tpot_slo_s=0.24),
        dict(e2e_slo_s=0.74),
        dict(first_answer_token_time_s=None),
        dict(first_answer_token_time_s=0.2),
        dict(first_token_time_s=-1),
        dict(completion_time_s=float("nan")),
        dict(first_token_time_s=None),
        dict(status="cancelled"),
        dict(reasoning_tokens=3),
        dict(metadata={}),
        dict(metadata=dict(record.metadata, finish_reason="length")),
        dict(metadata=dict(record.metadata, completed_thinking=False)),
    ],
)
def test_reject(change):
    assert not is_slo_met(replace(record, **change))


def test_boundary_and_goodput():
    single = replace(
        record,
        output_tokens=1,
        reasoning_tokens=0,
        is_simulated=True,
        metadata={},
        first_answer_token_time_s=0.25,
    )
    assert is_slo_met(record) and is_slo_met(single)
    m = compute_metrics([record, replace(record, status="pending")], "test", "test", False, 2)
    assert (m.slo_attainment_rate, m.slo_goodput_rps, m.slo_goodput_tok_per_s) == (0.5, 0.5, 1.5)
    assert m.answer_completion_rate == 0.5


class Tokenizer:
    all_special_ids = [2, 4]

    def decode(self, ids, **kwargs):
        return " " if ids == [3] else "x"


@pytest.mark.parametrize(
    "ids,stamp",
    [([1], None), ([1, 2], None), ([1, 2, 3, 4], None), ([1, 2, 3, 5], 0.6), ([1, 2, 5], 0.4)],
)
def test_boundary(ids, stamp):
    assert answer_boundary(ids, [(3, 0.4), (4, 0.6)], Tokenizer(), True, 2)[2] == stamp


def test_trace_clocks(tmp_path):
    p = tmp_path / "trace"
    p.write_text(
        '{"event":"enqueue","request_id":"r-1234abcd","monotonic_s":12}\n{"event":"admit","request_id":"r-1234abcd","monotonic_s":13}\n'
    )
    assert _ingest_trace(p)["lifecycle"] == {"enqueue": {"r": 12}, "admit": {"r": 13}}
