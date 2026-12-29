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
        targets = {"int-1": 50, "lng-1": 60, "lng-2": 60}
        return PaceGuard().limit(ids, 0, ceiling, usage, targets_ms=targets)

    assert PaceGuard().limit(["lng-1"], 0, 2048, 0) == budget(["int-1"])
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

    from benchmarks.reports.guarded_report import V4, evaluate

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
    from benchmarks.simulation.guarded_replay import Samples

    common = dict(prompt=100, granted=1, kv=0.4, continuous=1, ready=1)
    samples = Samples(
        [dict(**common, key="factor711-1", gap_ms=39), dict(**common, key="factor714-1", gap_ms=75)]
    )
    assert samples.near(100, 1, 0.4) == [39]


def test_guard_expands_only_for_urgent_work_with_unused_credit():
    def second(elapsed, prompts):
        guard = PaceGuard()
        guard.limit(["int-a"], 0, 2048, 0)
        guard.record({"int-a": 1})
        return guard.limit(["int-a"], elapsed, 2048, 0, prompts)

    urgent = [(850, 400)]
    assert second(0.02, urgent) > second(0.02, [])
    assert second(0.02, [(900, 2500)]) == second(0.02, [])
    assert second(0.02, [(10, 10)]) == second(0.02, [])
    assert second(0.05, urgent) == second(0.05, [])
    assert second(0.02, urgent) - second(0.02, []) <= 32


def test_guard_learns_from_continuous_mixed_grants_only():
    guard = PaceGuard()
    for i in range(20):
        guard.limit(["int-a"], i * 0.08, 2048, 0)
        guard.record({"int-a": 1, "lng-b": 100})
    assert 4 < guard.margin_ms <= 8
    for i in range(20, 65):
        guard.limit(["int-a"], i * 0.08, 2048, 0)
        guard.record({"int-a": 1})
    assert guard.margin_ms == 8
    guard.limit([], 90, 2048, 0)
    assert guard.margin_ms == 4


def test_native_prompt_deadlines_exclude_finished_prompts_and_cached_work():
    from headroom.engine.vllm_scheduler import prompt_deadlines

    def req(key, computed, output=0):
        return SimpleNamespace(
            request_id=key,
            num_prompt_tokens=300,
            num_computed_tokens=computed,
            num_output_tokens=output,
            arrival_time=10,
        )

    running = [req("lng-a", 150), req("int-b", 0, 1), req("int-c", 300)]
    running[0].sampling_params = SimpleNamespace(
        extra_args={"headroom": {"workload_class": "long_context"}}
    )
    waiting = [req("int-d", 0)]
    assert list(prompt_deadlines(running, waiting, {"int-d": 200}, 10.5)) == [
        (150, 2000),
        (100, 100),
    ]


def test_guard_does_not_count_credit_twice_or_expand_without_saving_a_turn():
    guard = PaceGuard()
    guard.limit(["int-a"], 0, 2048, 0)
    guard.record({"int-a": 1})
    # 8 ms saved. The ordinary chunk spends about 2 ms of that credit.
    n = guard.limit(["int-a"], 0.042, 2048, 0)
    assert guard.limit(["int-a"], 0.042, 2048, 0, [(n, 30)]) <= 1 + int(
        (58 - 6.9314 - 6.0149 - 1.2597 - 4) / 0.1897
    )
    assert guard.extra_tokens > 0
    assert guard.limit(["int-a"], 0.042, 2048, 0, [(2 * (n - 1) + 80, 30)]) == n


def test_guard_ignores_skips_and_unrelated_steps():
    guard = PaceGuard()
    for i in range(12):
        guard.limit(["int-a", "int-b"], i * 0.09, 2048, 0)
        guard.record({"int-a": 1, "lng-x": 100})
    assert guard.margin_ms == 4
    for i in range(12):
        key = f"int-new{i}"
        guard.limit([key], 2 + i * 0.09, 2048, 0)
        guard.record({key: 1, "lng-x": 100})
    guard.limit(["int-a"], 3.2, 2048, 0)
    assert guard.margin_ms == 4


def test_guard_tightest_stream_vetoes_expansion():
    guard = PaceGuard()
    guard.limit(["lng-a"], 0, 2048, 0)
    guard.record({"lng-a": 1})
    ids = ["lng-a", "int-b"]
    normal = guard.limit(ids, 0.015, 2048, 0)
    assert guard.limit(ids, 0.015, 2048, 0, [(normal, 30)]) == normal
