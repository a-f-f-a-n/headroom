"""Synthetic bypass regression. This tests the queue policy, not GPU service."""

from types import SimpleNamespace

from headroom.engine.admission import partition_waiting
from headroom.engine.policy_config import HeadroomVLLMConfig
from headroom.engine.service import ServiceTargets
from headroom.engine.telemetry import OnlineEngineTelemetry


def candidate(key, arrival, blocks):
    return SimpleNamespace(
        request_id=key, arrival_time=arrival, num_prompt_tokens=blocks * 16, num_output_tokens=0
    ), blocks


def decide(queue, running, now, live, policy="guarded_v4_table"):
    used = running * 25
    return partition_waiting(
        queue,
        1000 - used,
        1000,
        running,
        used / 1000,
        HeadroomVLLMConfig(policy=policy),
        live,
        now,
        16,
    )


def test_large_request_under_continuous_backfill():
    # One 25-block arrival per 10 ms, each holds its blocks for 10 steps.
    # Start with a full pipeline. Without the barrier, free space stays at 775.
    large = candidate("large", 0, 900)
    live = OnlineEngineTelemetry()
    live.targets["large"] = ServiceTargets.from_item({"workload_class": "long_context"})

    def first_admission(fraction):
        cfg = HeadroomVLLMConfig(policy="guarded_v4_table", starvation_slo_frac=fraction)
        ends = list(range(1, 11))
        for step in range(1, 10001):
            ends = [t for t in ends if t > step]
            now = step / 100
            small = candidate(str(step), now, 25)
            used = len(ends) * 25
            admitted, _ = partition_waiting(
                [large, small], 1000 - used, 1000, len(ends), used / 1000, cfg, live, now, 16
            )
            if large[0] in admitted:
                return step
            if small[0] in admitted:
                ends.append(step + 10)
        return None

    assert first_admission(1000) is None
    assert 1210 <= first_admission(0.55) <= 1220


def test_oldest_feasible_wins_even_if_scored_second():
    live = OnlineEngineTelemetry()
    large = candidate("large", 0, 900)
    small = candidate("small", 1, 25)
    queue = [small, large]
    assert decide(queue, 10, 2.74, live)[0] == [small[0]]
    assert decide(queue, 10, 4, live) == ([], [large[0], small[0]])
    assert decide(queue, 2, 4, live)[0] == [large[0], small[0]]
    assert decide(queue, 10, 4, live, "headroom_adaptive_v2")[0] == [small[0]]
    # Cancellation removes protection immediately.
    assert decide([small], 10, 4, live)[0] == [small[0]]


def test_impossible_request_does_not_force_drain_and_forecast_is_not_physical_size():
    live = OnlineEngineTelemetry()
    small = candidate("small", 9, 25)
    assert decide([candidate("too-big", 0, 1001), small], 10, 10, live)[0] == [small[0]]
    assert decide([candidate("too-big", 0, 1001), small], 0, 10, live)[0] == [small[0]]
    fits, _ = candidate("fits", 0, 999)
    assert decide([(fits, 1007), small], 10, 10, live)[0] == []
    assert decide([(fits, 1007), small], 0, 10, live)[0] == [fits]
