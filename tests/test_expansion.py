import pytest

from benchmarks.quality.cpu_answers import grade
from benchmarks.reports.expanded_report import summarize


def test_grade_requires_finished_visible_answer():
    assert grade("1,024.", True, False, ["1024"]) == (True, True)
    assert grade("1024", False, False, ["1024"]) == (False, False)
    assert grade("1024", True, True, ["1024"]) == (False, False)
    assert grade("1024</think>17", True, True, ["1024"]) == (True, False)


def test_unmatched_trials_rejected():
    row = dict(workload="dynamic", model="0_6", policy="fcfs", seed=910, blocks=64)
    with pytest.raises(ValueError, match="Incomplete"):
        list(summarize([row], ["dynamic"], [64]))
    with pytest.raises(ValueError, match="Duplicate"):
        list(summarize([row, row], ["dynamic"], [64]))


def test_format_adapter_checks_the_requested_parcel():
    from benchmarks.quality.parcel_format import extract

    prompt = "What is the tag of parcel 2? Return only the six digits."
    assert extract(prompt, "The tag of parcel 2 is **123456**.") == "123456"
    assert extract(prompt, "The tag of parcel 2 is 001234.") == "001234"
    assert extract(prompt, "The tag of parcel 21 is 123456.") is None
    assert extract(prompt, "The tag of parcel 2 is **123456.") is None
    assert extract(prompt, "123456 or 234567") is None
