from benchmarks.campaign import plan


def test_overload_matched_design():
    jobs = plan("overload")
    assert len(jobs) == 18
    slots = []
    for seed in range(1901, 1907):
        group = [jobs[f"cap{seed}-{i}"].copy() for i in range(3)]
        slots.append([j.pop("phase_variant", j.pop("policy")) for j in group])
        for j in group:
            j.pop("admission_mode", None)
        assert group[0] == group[1] == group[2]
        assert group[0].get("fixed", False) == (seed >= 1905)
    for row in slots + list(zip(*slots[:3], strict=True)):
        assert set(row) == {"fcfs", "guarded_v4_table", "deadline"}


def test_budgets_only_restrict_original_deadlines():
    from dataclasses import replace

    from benchmarks.reports.overload import sensitivity
    from headroom.types import RequestRecord

    hit = RequestRecord(
        "a",
        "interactive",
        0,
        10,
        0,
        1,
        0,
        0,
        0.5,
        0.5,
        0.5,
        ttft_slo_s=0.6,
        metadata={"finish_reason": "stop"},
    )
    slow = replace(
        hit, first_token_time_s=0.7, first_answer_token_time_s=0.7, completion_time_s=0.7
    )
    forced = replace(hit, metadata={"finish_reason": "length"})
    rows = [hit, slow, forced]
    stats = sensitivity(rows, False, 2)
    assert stats["within_300"] == 0
    assert stats["within_500"] == stats["within_1000"] == 0.5
    assert stats["interactive_hits"] == 1 and stats["long_context_n"] == 0
    assert sensitivity(rows, True, 2)["within_500"] == 1


def test_incomplete_seed_cannot_be_paired():
    import pytest

    from benchmarks.reports.overload import compare

    row = dict(model="0.6B", workload="sustained", rate=6, seed=1901, policy="deadline")
    with pytest.raises(ValueError, match="Unpaired"):
        compare([row])
    with pytest.raises(ValueError, match="Duplicate"):
        compare([row, row])
