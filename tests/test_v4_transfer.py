import pytest

from benchmarks.campaign import command, plan
from headroom.engine.vllm_runner import thinking_allowance


def test_thinking_allowance():
    assert [thinking_allowance(2048, n) for n in (0, 1, 8, 20)] == [1536, 1408, 512, 512]
    assert thinking_allowance(256, 0) == 128
    for args in [(255, 0), (1024, -1)]:
        with pytest.raises(ValueError):
            thinking_allowance(*args)


def test_transfer_controls_match():
    jobs = plan("v4_transfer")
    assert len(jobs) == 17
    assert all(jobs[f"prefix921-{i}"]["context"] == 2048 for i in range(3))
    for group in ("mixed920", "prefix921", "model922", "model923", "pressure924"):
        rows = [jobs[f"{group}-{i}"].copy() for i in range(3)]
        assert {r.pop("policy") for r in rows} == {"fcfs", "headroom_adaptive_v2", "guarded_v4"}
        assert rows[0] == rows[1] == rows[2]
    assert jobs["thinking925-1"] == dict(jobs["thinking925-0"], adaptive_thinking=True)
    assert [k for k, v in jobs.items() if "--adaptive-thinking" in command(k, v)] == [
        "thinking925-1"
    ]


def test_kv_budget_covers_configured_context_even_for_short_inputs():
    from benchmarks.campaign_preflight import check_kv_context

    with pytest.raises(ValueError, match="896 MiB"):
        check_kv_context("0.6B", 8192, 768)
    for job in plan("v4_transfer").values():
        check_kv_context(job.get("model", "0.6B"), job.get("context", 8192), job["kv_mib"])
