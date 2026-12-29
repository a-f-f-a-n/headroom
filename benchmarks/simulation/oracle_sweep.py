"""Length-privileged simulator references on the M15 evaluation grid."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from benchmarks.simulation.sweep import RATES, run, write

if __name__ == "__main__":
    jobs = product(range(5, 10), [192, 384], RATES, ["sjf_oracle", "srpt_oracle"])
    with ProcessPoolExecutor(max_workers=3) as pool:
        write(Path("experiments/oracle.csv"), list(pool.map(run, jobs)))
