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
