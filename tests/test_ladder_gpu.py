from benchmarks.campaign import plan
from benchmarks.reports.ladder_report import aggregate, label, probe_summary
from benchmarks.reports.slack_report import METRICS
from scripts.slack_t4 import queue


def test_paired_ladder_controls():
    jobs = plan("ladder")
    assert len(jobs) == 40
    compile(queue(jobs), "ladder", "exec")
    for seed in range(1501, 1506):
        group = [v for k, v in jobs.items() if k.startswith(f"ladder{seed}-")]
        assert {label(v) for v in group} == {
            "headroom_adaptive_v2",
            "headroom_adaptive_v2_async",
            "guarded_v4",
            "guarded_v4_page",
            "guarded_v4_hybrid",
            "guarded_v4_online",
            "guarded_v4_table",
        }
        assert all(v["seed"] == seed and v["requests"] == 96 and v["rate"] == 6 for v in group)


def test_pair_by_seed_and_measure_only_matching_shapes():
    rows = [
        dict(
            {m: 0 for m in METRICS},
            seed=i,
            policy=p,
            key=f"{p}{i}",
            n=1,
            slo_passes=0,
            accepted=0,
            incomplete=0,
            **{m + "_misses": 0 for m in ("ttft", "ttfat", "tpot", "e2e")},
        )
        for i, p in [(1, "a"), (2, "b"), (2, "a"), (1, "b")]
    ]
    data = aggregate(rows, {r["key"]: {"req": [int(r["key"] == "b2")]} for r in rows})
    assert data["contrasts"]["b minus a"]["changed_by_seed"] == [0, 1]
    result = probe_summary(
        [
            dict(matched=False, target_prompt=32),
            dict(
                matched=True,
                target_prompt=64,
                decoders=2,
                kv=0.2,
                prompt=64,
                gap_ms=30,
                predicted_ms=40,
            ),
        ]
    )
    assert result["all"]["offered"] == 2 and result["all"]["matched"] == 1
    assert result["all"]["table"]["mae"] == 10


def test_split_ladder_keeps_seed_groups():
    import pytest

    from scripts.slack_t4 import split_ladder

    jobs = plan("ladder")
    assert len(split_ladder(jobs, ["ladder1501", "probe"])) == 8
    assert len(split_ladder(jobs, ["control1501", "ladder1502"])) == 11
    with pytest.raises(ValueError):
        split_ladder(jobs, ["ladder1503-1"])
