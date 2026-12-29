import csv
from collections import defaultdict

import numpy as np
import pytest

from benchmarks.reports.mixed_report import MEASURES, ROOT, SCENARIOS, load
from benchmarks.simulation.mixed import CLASSES
from benchmarks.simulation.replication import POLICIES, SEEDS, contrasts, summary


def test_replication_complete_and_paired():
    groups = defaultdict(dict)
    path = ROOT / "replication.csv"
    with path.open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in ("seed", "mix", "rate", "blocks", "policy"))
            assert r["group"] not in groups[key]
            groups[key][r["group"]] = r
    assert len(groups) == len(SCENARIOS) * len(SEEDS) * len(POLICIES)
    for key, run in groups.items():
        assert set(run) == {"all", *CLASSES}
        assert int(run["all"]["n"]) == 30
        for k in ("n", "hits", "failed", "preemptions", "recomputed", "wait10"):
            assert int(run["all"][k]) == sum(int(run[c][k]) for c in CLASSES)
        assert min(float(run[c]["attainment"]) for c in CLASSES) == float(run["all"]["worst"])
        assert run["all"]["jain"] or not int(run["all"]["hits"])
        for cls in CLASSES:
            assert run[cls]["n"] == groups[(*key[:-1], "fcfs")][cls]["n"]


def test_replication_table_matches_run_data():
    data = load(ROOT / "replication.csv", SEEDS, POLICIES)
    with (ROOT / "replication_summary.csv").open() as f:
        for expected, actual in zip(csv.DictReader(f), summary(data), strict=True):
            assert expected["policy"] == actual["policy"]
            assert expected["blocks"] == str(actual["blocks"])
            for k in MEASURES:
                assert float(expected[k]) == pytest.approx(actual[k], abs=1e-6)


def test_sign_flip_unit_is_seed():
    data = {p: np.full((10, 20, len(MEASURES)), float(p == "adaptive_v3")) for p in POLICIES}
    row = next(contrasts(data))
    assert row["low"] == row["high"] == row["delta"] == 1
    assert row["sign_flip_p"] == 2 / 1024
