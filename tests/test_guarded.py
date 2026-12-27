from types import SimpleNamespace

from benchmarks.campaign import plan
from headroom.engine.vllm_scheduler import PaceGuard, prepare_running


def test_guard_only_spends_earned_time_and_forgets_departures():
    guard = PaceGuard()
    short = ["int-1"]
    assert guard.limit([], 0, 2048, 0) == 2048
    initial = guard.limit(short, 1, 2048, 0)
    guard.record({"int-1": 1})
    assert guard.limit(short, 1.01, 2048, 0) > initial
    assert guard.limit(short, 1.12, 2048, 0) < initial
    assert guard.limit([], 2, 2048, 0) == 2048
    assert guard.limit(short, 3, 2048, 0) == initial


def test_guard_respects_tightest_target_occupancy_and_native_limit():
    def budget(ids, usage=0, ceiling=2048):
        return PaceGuard().limit(ids, 0, ceiling, usage)

    assert budget(["lng-1"]) > budget(["int-1"]) > budget(["int-1"], 0.9)
    assert budget(["int-1", "lng-1"]) < budget(["lng-1", "lng-2"])
    assert budget(["int-1"], ceiling=12) == 12
    running = [
        SimpleNamespace(request_id=k, num_computed_tokens=n, num_prompt_tokens=9)
        for k, n in [("lng-1", 1), ("int-1", 9), ("lng-2", 10)]
    ]
    assert prepare_running(running, "guarded_v4") == ["int-1", "lng-2"]
    assert running[-1].request_id == "lng-1"


def test_guarded_trials_are_paired_and_fresh():
    jobs = plan("guarded")
    assert len(jobs) == 16
    for seed in range(801, 809):
        group = [p for p in jobs.values() if p["seed"] == seed]
        assert {p["policy"] for p in group} == {"headroom_adaptive_v2", "guarded_v4"}
        assert all(p["rate"] == 6 and p["requests"] == 96 for p in group)


def test_comparison_rejects_aggregate_gain_with_short_losses_or_skips():
    import pytest

    from benchmarks.guarded_report import V4, evaluate

    rows = [
        dict(
            seed=r["seed"],
            policy=r["policy"],
            goodput=4 + int(r["policy"] == V4),
            slo_passes=80,
            short=40,
            docs=40,
            correct=0,
            correct_goodput=0,
            retrieval_goodput=3,
            ttft_p95_s=1,
            gap_max_ms=40,
            failed=0,
            truncated=0,
            answers=96,
            skips=0,
        )
        for r in plan("guarded").values()
    ]
    assert evaluate(rows)["passes"]
    row = next(r for r in rows if r["policy"] == V4)
    row["short"] -= 1
    assert not evaluate(rows)["passes"]
    row.update(short=40, skips=1)
    assert not evaluate(rows)["passes"]
    with pytest.raises(ValueError):
        evaluate(rows[:-1])


def test_replay_cost_uses_development_steps_only():
    from benchmarks.guarded_replay import Samples

    common = dict(prompt=100, granted=1, kv=0.4, continuous=1, ready=1)
    samples = Samples(
        [dict(**common, key="factor711-1", gap_ms=39), dict(**common, key="factor714-1", gap_ms=75)]
    )
    assert samples.near(100, 1, 0.4) == [39]
