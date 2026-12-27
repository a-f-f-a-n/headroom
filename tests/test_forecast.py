from headroom.engine.forecast import GrowthForecast, release_cost
from headroom.engine.vllm_scheduler import PaceGuard
from headroom.schedulers import make_policy


def test_remaining_depends_on_surviving_completions_only():
    f = GrowthForecast()
    for n in (4, 5, 6, 7, 40, 50, 60, 70):
        f.observe("reasoning", n)
    assert f.remaining("reasoning", 10) == 50
    assert f.growth("reasoning", 10, 100, 1, 64) == 2
    assert f.growth("reasoning", 10, 100, 3, 64) == 0
    f.observe("reasoning", 80)
    assert f.remaining("reasoning", 10) == 60
    assert make_policy("guarded_v4").oracle is False


def test_release_priority_protects_near_completion_and_repeated_eviction():
    def cost(remaining=300, repeats=0, cached=0):
        return release_cost(10, 620, cached, remaining, repeats, False)

    assert cost(5) < cost() < cost(cached=500)
    assert cost(repeats=2) < cost()


def test_explicit_target_beats_prefix_and_light_mode_needs_credit():
    g = PaceGuard()
    small = g.limit(["unknown"], 0, 2048, 0)
    assert g.limit(["unknown"], 0, 2048, 0, targets_ms={"unknown": 60}) > small
    for i in range(1, 5):
        g.record({"unknown": 1})
        g.limit(["unknown"], 0.01 * i, 2048, 0, [(900, 1800)])
    assert g.mode == "light" and g.extra_tokens > 32
    g.limit(["unknown"], 0.05, 2048, 0.9)
    assert g.mode == "pressure" and g.extra_tokens == 0
