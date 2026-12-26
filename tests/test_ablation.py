from types import SimpleNamespace

from benchmarks.ablate import ElasticReserve
from headroom.schedulers import HeadroomAdaptiveV2Policy


def test_reserve_reacts_to_preemption():
    state = SimpleNamespace(kv_occupancy=0.85, total_kv_blocks=100)
    base = HeadroomAdaptiveV2Policy()
    elastic = ElasticReserve()
    assert elastic.admission_block_reserve(state) == base.admission_block_reserve(state) // 2
    for p in (base, elastic):
        p.on_step_complete(0.05, 0, 1, 1)
    assert elastic.admission_block_reserve(state) == base.admission_block_reserve(state)
