"""Exploratory CPU sensitivity analysis after the initial ladder."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from benchmarks.simulation.sweep import write
from benchmarks.simulation.v4_ladder import sweep
from headroom.engine.vllm_scheduler import CalibratedGuard
from headroom.schedulers import make_policy

SETTINGS = {
    "guarded_v4": None,
    **{f"credit_{f}_{ms}": (f, ms) for f, ms in product((0.25, 0.5, 0.75), (0, 4, 8))},
}


def build(name):
    if name == "guarded_v4":
        return make_policy(name)
    f, ms = SETTINGS[name]
    policy = make_policy("guarded_v4_online")
    policy.guard = CalibratedGuard(fraction=f, buffer_ms=ms)
    return policy


def trial(seed):
    return sweep((seed, (6, 137)), SETTINGS, build)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for batch in pool.map(trial, range(1401, 1409)) for r in batch]
    write(Path("experiments/v4_credit.csv"), rows)
