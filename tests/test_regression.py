from types import SimpleNamespace

from benchmarks.campaign import plan
from headroom.engine.vllm_scheduler import prepare_running


def test_stable_decode_partition_and_ready_snapshot():
    running = [
        SimpleNamespace(request_id=str(i), num_computed_tokens=n, num_prompt_tokens=10)
        for i, n in enumerate([1, 10, 4, 11])
    ]
    assert prepare_running(running, "adaptive_v3") == ["1", "3"]
    assert [r.request_id for r in running] == list("0123")
    assert prepare_running(running, "paced_decode_first") == ["1", "3"]
    assert [r.request_id for r in running] == list("1302")


def test_diagnostic_grid():
    jobs = plan("regression")
    for seed in [510, 711, 712, 713, 714]:
        group = [p for k, p in jobs.items() if k.startswith(f"factor{seed}-")]
        assert len(group) == len({p["policy"] for p in group}) == 5
        assert all(p["seed"] == seed and p["rate"] == 6 for p in group)
    assert sorted(p["seqs"] for k, p in jobs.items() if k.startswith("limit")) == [1, 2, 4, 8, 16]
    assert jobs["alone-0"]["isolated"]


def test_trace_excludes_warmup_counts_skips_and_rejects_partial_service():
    import pytest

    from benchmarks.reports.regression import service, trace_summary

    def step(t, ready, grants):
        return dict(
            event="step",
            monotonic_s=t,
            step=t,
            num_running=2,
            num_waiting=0,
            token_limit=10,
            scheduled_tokens=sum(grants.values()),
            ready_decodes=ready,
            allocations=grants,
            kv_usage=0.2,
        )

    x = "int-0010-0123abcd"
    y = "lng-0001"
    rows = [
        SimpleNamespace(request_id=k, output_tokens=n, num_preemptions=0)
        for k, n in [("int-0010", 3), (y, 1)]
    ]
    events = [
        step(0, [], {"warmup": 1}),
        step(1, [], {x: 8}),
        step(2, [x], {y: 10}),
        step(3, [x], {y: 10}),
        step(4, [x], {x: 1}),
        step(5, [x], {x: 1}),
    ]
    steps, skips, longest, lost = service(events, rows)
    assert len(steps) == 5
    assert skips["int-0010"] == longest["int-0010"] == 2
    assert lost["int-0010"] == 2000
    s = trace_summary(steps)
    assert s["missed_at_cap"] == 2 and s["skip_rate"] == 0.5
    with pytest.raises(ValueError, match="Unmatched decode"):
        service(events[:-1], rows)


def test_factorial_effects_are_paired():
    from benchmarks.reports.regression import FIRST, SEEDS, V2, V3, effects

    metrics = (
        "slo_passes",
        "goodput",
        "correct_goodput",
        "retrieval_goodput",
        "skip_rate",
        "tpot_p95_s",
        "ttft_p95_s",
        "mean_running",
    )
    pairs = {
        s: {
            p: dict.fromkeys(metrics, s + d)
            for p, d in [(V2, 0), ("elastic_reserve", 1), ("paced_only", -10), (V3, -5), (FIRST, 0)]
        }
        for s in SEEDS
    }
    actual = {r["effect"]: r["mean"] for r in effects(pairs)}
    assert actual["cap"] == -8
    assert actual["reserve"] == 3
    assert actual["interaction"] == 4
    assert actual["decode_first_minus_v3"] == 5


def test_transfer_sources():
    import pytest

    from benchmarks.simulation.transfer import SOURCES, window

    seen = set()
    for source in SOURCES:
        for i in range(10):
            rows = window(source, i, 0.3)
            assert rows[0].arrival_time_s == 0
            assert rows[-1].arrival_time_s == pytest.approx(59 / 0.3)
            for r in rows:
                assert r.request_id not in seen
                seen.add(r.request_id)
    assert len(seen) == 1200 and "azure600" not in seen and "azure601" in seen


def test_budget_sharing_is_not_a_decode_reservation():
    from benchmarks.analysis.order_probe import allocate
    from headroom.schedulers.base import BatchPlan

    plan = BatchPlan(prefill_chunks={"prompt": 500}, decode_ids=list("abcd"))
    early = allocate(plan, ["prompt", *plan.decode_ids], 104)
    late = allocate(plan, [*plan.decode_ids, "prompt"], 104)
    assert early.decode_ids == [] and early.prefill_chunks == {"prompt": 104}
    assert late.decode_ids == plan.decode_ids and late.prefill_chunks == {"prompt": 100}


def test_interval_estimator_can_drop_negative_coefficients():
    import numpy as np

    from benchmarks.analysis.step_fidelity import nonnegative

    x = np.array([[1.0, 0], [1, 1], [1, 2]])
    assert np.allclose(nonnegative(x, np.array([2.0, 3, 4])), [2.0, 1])
    assert np.allclose(nonnegative(x, np.array([4.0, 3, 2])), [3.0, 0])


def test_negative_or_unrelated_parcel_not_correct():
    from benchmarks.quality.parcel_quality import affirmative

    assert affirmative("The tag of parcel 9 is **123456**.", "9", "123456")
    assert not affirmative("The tag of parcel 8 is **123456**.", "9", "123456")
    assert not affirmative("The tag of parcel 9 is not 123456.", "9", "123456")


def test_identical_subset_checks_tokens_not_lengths():
    from benchmarks.analysis.matched_regression import matched
    from benchmarks.plots.decoder_view import NAMES

    groups = {
        p: {k: SimpleNamespace(metadata={"output_ids": [1, 2]}) for k in ("a", "b")} for p in NAMES
    }
    groups["adaptive_v3"]["b"].metadata["output_ids"] = [1, 3]
    assert matched(groups) == ["a"]


def test_exploratory_pace_counts_keep_client_and_scheduler_clocks_separate(monkeypatch):
    from benchmarks.analysis import pace_residuals as pace

    monkeypatch.setattr(pace, "NAMES", ["p"])
    runs = [{"key": "factor1", "policy": "p"}]
    rows = [
        dict(
            key="factor1",
            cls=cls,
            passed=0,
            pass_tpot=0,
            target=0.05,
            tpot=0.059,
            max_chunk_gap=0.20,
        )
        for cls in ("interactive", "long_context")
    ]
    steps = [
        dict(key="factor1", prompt=p, continuous=c, granted=g, gap_ms=gap)
        for p, c, g, gap in [(0, 1, 1, 11), (5, 1, 1, 52), (5, 0, 1, 111), (5, 1, 0, 999)]
    ]
    assert [(r["within_10ms_over"], r["gap_4x"]) for r in pace.diagnose(runs, rows)] == [(1, 0)] * 2
    assert [(r["median_ms"], r["over_50"]) for r in pace.intervals(runs, steps)] == [
        (11, 0),
        (52, 1),
    ]
