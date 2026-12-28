from benchmarks.campaign import plan
from headroom.engine.vllm_scheduler import PaceGuard, SlackGuard, guard_for


def test_gate_opens_only_after_recovery():
    guard = guard_for("guarded_v4_slack")
    assert isinstance(guard, SlackGuard) and type(guard_for("guarded_v4")) is PaceGuard

    def run(t, n):
        return guard.limit(["int-1"], t, 2048, 0, [(n, 600)])

    assert run(0, 20) == 2048
    assert run(0, 1000) == 561
    assert run(0, 150) == 561
    assert run(0, 20) == 2048
    guard.record({"int-1": 1})
    assert run(0.09, 700) == 1
    assert guard.limit([], 0.10, 2048, 0, [(1000, 600)]) == 2048


def test_slack_campaign_matches():
    jobs = plan("slack")
    assert len(jobs) == 24
    for i in range(1201, 1209):
        cases = [jobs[f"slack{i}-{j}"].copy() for j in range(3)]
        assert {r.pop("policy") for r in cases} == {
            "headroom_adaptive_v2",
            "guarded_v4",
            "guarded_v4_slack",
        }
        assert cases[0] == cases[1] == cases[2]
