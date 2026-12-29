"""Secondary sensitivity check on the common set of identical generated sequences."""

from pathlib import Path

from benchmarks.plots.decoder_view import NAMES
from benchmarks.reports.regression import SEEDS
from benchmarks.reports.regression_tables import raw, read_csv
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import is_slo_met, timing_checks


def matched(group):
    if set(group) != set(NAMES):
        raise ValueError("Missing treatment")
    base = next(iter(group.values()))
    if any(set(records) != set(base) for records in group.values()):
        raise ValueError("Missing request")
    return sorted(
        k
        for k in base
        if all(
            rows[k].metadata["output_ids"] == base[k].metadata["output_ids"]
            for rows in group.values()
        )
    )


def comparison(runs):
    for seed in SEEDS:
        groups = {
            r["policy"]: raw("gpu_regression", r["key"])[1]
            for r in runs
            if r["key"].startswith("factor") and int(r["seed"]) == seed
        }
        ids = matched(groups)
        for policy in NAMES:
            rows = [groups[policy][k] for k in ids]
            yield dict(
                seed=seed,
                policy=policy,
                identical=len(rows),
                hits=sum(map(is_slo_met, rows)),
                short=sum(r.workload_class == "interactive" for r in rows),
                short_hits=sum(r.workload_class == "interactive" and is_slo_met(r) for r in rows),
                pace_miss=sum(not timing_checks(r)["tpot"] for r in rows),
            )


if __name__ == "__main__":
    write(Path("experiments/regression/identical.csv"), list(comparison(read_csv("runs.csv"))))
