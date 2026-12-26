import json
from pathlib import Path

from scripts.pilot_report import first_difference, report


def test_prefix_difference():
    assert first_difference([1], [1, 2]) == 1
    assert first_difference([2], [1]) == 0
    assert first_difference([], []) is None


def test_replay_m24():
    directory = Path(__file__).resolve().parents[1] / "results/gpu_m24"
    result = report(directory)
    expected = json.loads((directory / "comparison.json").read_text())
    for summary in expected["runs"].values():
        assert summary.pop("decoded_boundary_errors") == []
    assert result == expected
    assert not result["parity"]
    assert len(result["differences"]["fcfs vs fcfs_instrumented"]) == 5


def test_stock_repeat_m25():
    directory = Path(__file__).resolve().parents[1] / "results/gpu_m25"
    result = report(directory)
    assert len(result["differences"]["fcfs vs fcfs_repeat"]) == 7
    assert len(result["differences"]["fcfs vs fcfs_instrumented"]) == 6
    assert len(result["differences"]["fcfs_instrumented vs fcfs_repeat"]) == 4
    assert all(not trial["clock_errors"] for trial in result["runs"].values())
