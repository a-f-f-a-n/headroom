from benchmarks.campaign import command, plan
from headroom.engine.vllm_runner import VLLMRunConfig, _build_prompts


def test_controls():
    jobs = plan("controls")
    assert len(jobs) == 6
    for k, v in jobs.items():
        compile(command(k, v), k, "exec")
        if k.startswith("serial"):
            assert v["seqs"] == 1 and v["policy"] == "fcfs"
    rows = _build_prompts(VLLMRunConfig(fixed_output_length=True, num_prompts=12))
    assert all(r["ignore_eos"] for r in rows)


def test_heldout():
    assert plan("heldout") == plan("heldout")
    assert len(plan("heldout")) == 10
    for seed in range(101, 106):
        jobs = [j for j in plan("heldout").values() if j["seed"] == seed]
        assert {j["policy"] for j in jobs} == {"fcfs", "headroom_adaptive_v2"}
        cfg = VLLMRunConfig(
            workload_mode="graded_holdout", num_prompts=96, seed=seed, arrival_rate_rps=24
        )
        rows = _build_prompts(cfg)
        assert len(rows) == 96 and all(r["gold"] in r["prompt"] for r in rows)
        assert all("Parcel" in r["prompt"] for r in rows)
        assert all(
            b["arrival_time_s"] > a["arrival_time_s"] for a, b in zip(rows, rows[1:], strict=False)
        )
        assert rows == _build_prompts(cfg)


def test_campaign_matrix():
    primary = plan("primary")
    assert len(primary) == 26
    assert len(plan("generalization")) == 14
    assert sum(j["requests"] for j in primary.values()) == 1984
    for jobs in (primary, plan("generalization"), plan("invariance")):
        for key, args in jobs.items():
            compile(command(key, args), key, "exec")


def test_paired_seeds():
    from scripts.campaign_report import contrasts

    rows = {}
    for seed in range(101, 106):
        for policy in ("fcfs", "headroom_adaptive_v2"):
            x = seed + (policy != "fcfs")
            rows[f"eval{seed}-{policy}"] = dict(
                seed=seed,
                policy=policy,
                goodput=x,
                correct_goodput=x,
                retrieval_goodput=x,
                accuracy=x,
                ttft_p95_s=x,
                e2e_p95_s=x,
                awaiting_first_token_change=x,
            )
    assert contrasts(rows)["goodput"]["ci95"] == [1.0, 1.0]
    rows.popitem()
    assert contrasts(rows) == {}


def test_real_controls_verified():
    import json
    from pathlib import Path

    import pytest

    from benchmarks.campaign import verify_campaign

    root = Path(__file__).resolve().parents[1] / "results/gpu_controls"
    commit = json.loads((root / "usage.json").read_text())["commit"]
    jobs = plan("controls")
    verify_campaign(root / "artifacts.zip", jobs, commit)
    jobs["serial-0"]["seqs"] = 2
    with pytest.raises(ValueError, match="settings"):
        verify_campaign(root / "artifacts.zip", jobs, commit)


def test_exploratory_value():
    from scripts.campaign_report import unique_value

    assert unique_value("Tag 123456. Final 123456", "123456")
    assert not unique_value("123456 or 654321", "123456")
    assert not unique_value("1123456", "123456")


def test_tied_pairs():
    from scripts.campaign_report import paired

    assert paired([0, 1, 1, 1, 0])["sign_flip_p"] == 0.25
    assert paired([0] * 5)["sign_flip_p"] == 1


def test_kernel_overlap():
    from headroom.profiling.kernel_summary import summarize_events

    events = [dict(ph="X", cat="kernel", name="k", ts=t, dur=5) for t in (0, 3, 10)]
    stats = summarize_events(events)
    assert stats["kernel_union_us"] == 13
    assert stats["summed_kernel_us"] == 15
    assert stats["kernel_count"] == 3


def test_heldout_replay():
    import json
    from pathlib import Path

    from benchmarks.simulation.campaign_replay import replay

    root = Path(__file__).resolve().parents[1]
    for name in ("primary", "boundary"):
        p = root / "results" / ("gpu_" + name)
        baseline = json.loads((p / "replay.json").read_text())
        assert replay(p) == baseline
        assert len(baseline["runs"]) == 10


def test_archived_campaign_counts_and_provenance():
    import hashlib
    import json
    from pathlib import Path

    from benchmarks.campaign import verify_campaign

    total = trials = 0
    for name in (
        "controls",
        "primary",
        "boundary",
        "followup",
        "diagnostics",
        "sizes",
        "l4_partial",
        "retry_l4",
    ):
        d = Path(__file__).resolve().parents[1] / "results" / f"gpu_{name}"
        ledger = json.loads((d / "usage.json").read_text())
        report = json.loads((d / "report.json").read_text())
        path = d / "artifacts.zip"
        assert (
            ledger["stop_requested"]
            and hashlib.sha256(path.read_bytes()).hexdigest() == ledger["sha256"]
        )
        jobs = ledger["jobs"]
        if name == "l4_partial":
            jobs = {k: jobs[k] for k in ledger["finished"]}
            assert report["partial"]
        else:
            assert ledger["stage"] == "complete"
        verify_campaign(path, jobs, ledger["commit"])
        assert jobs.keys() == report["runs"].keys()
        trials += len(jobs)
        total += sum(r["n"] for r in report["runs"].values())
    assert (trials, total) == (79, 3904)
