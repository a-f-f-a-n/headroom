from types import SimpleNamespace

from benchmarks.simulation.ablate import ElasticReserve
from headroom.schedulers import HeadroomAdaptiveV2Policy


def test_reserve_reacts_to_preemption():
    state = SimpleNamespace(kv_occupancy=0.85, total_kv_blocks=100)
    base = HeadroomAdaptiveV2Policy()
    elastic = ElasticReserve()
    assert elastic.admission_block_reserve(state) == base.admission_block_reserve(state) // 2
    for p in (base, elastic):
        p.on_step_complete(0.05, 0, 1, 1)
    assert elastic.admission_block_reserve(state) == base.admission_block_reserve(state)


def test_gpu_reserve_matches_experimental_rule():
    from headroom.engine.vllm_scheduler import (
        HeadroomVLLMConfig,
        can_admit_request,
        dynamic_reserve_blocks,
    )

    cfg = HeadroomVLLMConfig(policy="elastic_reserve")
    sim = ElasticReserve()
    for pressure in (0, 0.099, 0.1, 1, 3):
        sim.preempt_pressure = pressure
        for usage in (0.4, 0.6, 0.79, 0.9):
            state = SimpleNamespace(kv_occupancy=usage, total_kv_blocks=97)
            expected = sim.admission_block_reserve(state)
            assert dynamic_reserve_blocks(97, usage, cfg, sim) == expected
            assert can_admit_request(1, expected + 2, 97, 1, usage, cfg, sim)
            assert not can_admit_request(1, expected + 1, 97, 1, usage, cfg, sim)
