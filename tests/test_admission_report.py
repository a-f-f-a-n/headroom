import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.reports.admission_report import audit
from headroom.engine.service import ServiceTargets


def test_engine_targets_and_age_events():
    targets = ServiceTargets.from_item({"workload_class": "long_context"}).extra_args()["headroom"]
    records = [SimpleNamespace(request_id="opaque", **targets)]
    events = [
        dict(event="enqueue", request_id="opaque-0123abcd", **targets),
        dict(event="step", step=1, blocked_for_age=True),
    ]
    assert audit(events, records, "hard") == dict(steps=1, blocked_steps=1)
    with pytest.raises(ValueError, match="telemetry"):
        audit(events, records, "off")
    events[0]["ttft_slo_s"] = 0.6
    with pytest.raises(ValueError, match="targets"):
        audit(events, records, "hard")


def test_reservation_windows_match_default():
    def index(row):
        return tuple(row[k] for k in ("source", "window", "rate", "blocks"))

    with Path("experiments/service_windows.csv").open() as f:
        baseline = {index(r): r for r in csv.DictReader(f) if r["policy"] == "guarded_v4_table"}
    with Path("experiments/reservation.csv").open() as f:
        trials = list(csv.DictReader(f))
    assert len(baseline) == 72
    assert len(trials) == 216
    for mode in ("off", "hard", "gradual"):
        assert {index(r) for r in trials if r["mode"] == mode} == baseline.keys()
    for row in trials:
        if row["mode"] == "hard":
            previous = baseline[index(row)]
            for field in ("hits", "long_hits", "failed", "preemptions", "goodput"):
                assert row[field] == previous[field]
            assert row["ttft_ms"] == previous["ttft_p95_ms"]


def test_ttft_tail_uses_same_requests_for_each_phase():
    from benchmarks.analysis.ttft_tail import report

    rows = report()
    assert len(rows) == 6
    for row in rows:
        assert row["n"] == row["long"]
        assert row["ttft_ms"] == pytest.approx(
            row["ingress_ms"] + row["queue_ms"] + row["scheduled_to_token_ms"]
        )


def test_verified_t4_admission_pairs():
    from benchmarks.reports.admission_report import contrasts, evaluate

    rows = evaluate()
    assert len(rows) == 4
    assert all(r["failed"] == 0 and r["n"] == r["length_stops"] == 24 for r in rows)
    assert sum(r["blocked_steps"] for r in rows) == 700
    assert sum(r["pair_sequence_diffs"] for r in rows if r["mode"] == "hard") == 3
    stats = {x["metric"]: x for x in contrasts(rows)}
    assert stats["hits"] == dict(metric="hits", pairs=2, mean=0.5, low=0, high=1, p=1)
