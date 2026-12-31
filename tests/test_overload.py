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
