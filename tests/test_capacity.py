from benchmarks.campaign import plan
from benchmarks.reports.capacity_report import POLICIES, passes, summarize
from benchmarks.reports.ladder_report import label
from headroom.engine.vllm_runner import VLLMRunConfig, _build_prompts
from headroom.workloads.capacity import RATES


def test_capacity_schedules_and_trace_lengths():
    cfg = VLLMRunConfig(workload_mode="capacity", num_prompts=384)
    prompts = _build_prompts(cfg)
    assert len({p["request_id"] for p in prompts}) == 384
    for rate in RATES:
        group = [p for p in prompts if p["regime_phase"] == str(rate)]
        assert len(group) == 48
        assert 46 < (group[-1]["arrival_time_s"] - group[0]["arrival_time_s"]) * rate < 48
    cfg.workload_mode = "azure"
    cfg.num_prompts = 24
    cfg.fixed_output_length = True
    cfg.arrival_rate_rps = 2
    group = _build_prompts(cfg)
    assert len(group[0]["prompt_token_ids"]) == 1062
    assert group[0]["max_tokens"] == 393
    assert abs(group[-1]["arrival_time_s"] - 11.5) < 1e-8


def test_policy_controls_and_contiguous_gate():
    jobs = plan("capacity")
    assert len(jobs) == 24
    for seed in {j["seed"] for j in jobs.values()}:
        group = [j for j in jobs.values() if j["seed"] == seed]
        assert {label(j) for j in group} == set(POLICIES)
        assert (
            len(
                {
                    tuple(
                        sorted(
                            (k, v) for k, v in j.items() if k not in ("policy", "async_scheduling")
                        )
                    )
                    for j in group
                }
            )
            == 1
        )
    base = dict(
        n=48, hits=48, ttft=299, growth=0, spill=False, failed=0, length_stops=0, ttft_missing=0
    )
    assert passes([base, base, dict(base, hits=47)])
    for key, value in dict(
        ttft=300, growth=301, spill=True, failed=1, length_stops=1, hits=46
    ).items():
        assert not passes([base, base, dict(base, **{key: value})])
    rows = [
        dict(
            base,
            rate=rate,
            workload="capacity",
            seed=seed,
            policy=p,
            ttfat=10,
            tpot=20,
            e2e=30,
            goodput=1,
            attainment=100,
            tokens_s=10,
            spill=rate == 5,
        )
        for rate in RATES
        for seed in (1601, 1602, 1603)
        for p in POLICIES
    ]
    assert set(summarize(rows)["capacity"].values()) == {4}


def test_sustained_uses_equal_duration_and_fresh_inputs():
    jobs = plan("sustained")
    assert {label(j) for j in jobs.values()} == set(POLICIES)
    cfg = VLLMRunConfig(workload_mode="sustained", num_prompts=1080, seed=1641)
    prompts = _build_prompts(cfg)
    assert len({p["request_id"] for p in prompts}) == 1080
    for i, rate in enumerate((4, 5, 6)):
        rows = [p for p in prompts if p["regime_phase"] == str(rate)]
        assert len(rows) == 72 * rate
        assert 0 <= rows[0]["arrival_time_s"] - 81 * i < 0.25
        assert 71.7 < rows[-1]["arrival_time_s"] - 81 * i < 72


def test_sustained_tpot_sensitivity():
    import csv
    from pathlib import Path

    from benchmarks.analysis.tpot_sensitivity import rescore

    rows = rescore()
    with Path("experiments/tpot_sensitivity.csv").open() as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rows]
    with Path("experiments/sustained.csv").open() as f:
        baseline = {(r["policy"], int(r["rate"])): int(r["hits"]) for r in csv.DictReader(f)}
    assert {(r["policy"], r["rate"]): r["hits"] for r in rows if r["factor"] == 1} == baseline
    assert [r["hits"] for r in rows if r["rate"] == 6 and r["factor"] == 2.5] == [431, 379, 432]


def test_guarded_confirmation_balances_policy_order_and_repeats_original_seed():
    jobs = plan("guarded_sustained")
    assert len(jobs) == 9
    for i in range(3):
        assert {label(jobs[f"cap{s}-{i}"]) for s in (1641, 1642, 1643)} == set(POLICIES)
    for key, job in jobs.items():
        original = next(j for j in plan("sustained").values() if label(j) == label(job))
        if job["seed"] == 1641:
            assert original == plan("sustained")[key]
        expected = dict(original, seed=job["seed"])
        if original["policy"] != "fcfs":
            expected["admission_mode"] = "hard"
        assert job == expected


def test_guarded_confirmation_archives_and_sensitivity():
    import csv
    import json
    from pathlib import Path

    from benchmarks.analysis.tpot_sensitivity import rescore_archives
    from benchmarks.reports.guarded_sustained import CAMPAIGN, ROOTS, engine_checks

    saved = json.loads(Path("experiments/guarded_sustained.json").read_text())
    checks = engine_checks(ROOTS)
    assert checks == saved["guard"]
    assert len(checks) == 6
    with Path("experiments/guarded_sustained_sensitivity.csv").open() as f:
        rows = rescore_archives(ROOTS, CAMPAIGN)
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rows]
    for cell in saved["series"]:
        scores = [
            r
            for r in rows
            if r["factor"] == 1 and r["policy"] == cell["policy"] and r["rate"] == cell["rate"]
        ]
        assert len(scores) == 3
        assert sum(r["hits"] for r in scores) == cell["hits"]
