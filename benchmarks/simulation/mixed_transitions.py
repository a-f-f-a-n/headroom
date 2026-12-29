"""Determine whether the same requests pass across policies on the earlier mixed T4 trials."""

from pathlib import Path

from benchmarks.analysis.deadlines import read
from benchmarks.reports.regression import V3
from benchmarks.simulation.mixed import V2
from benchmarks.simulation.sweep import write
from headroom.metrics.collector import answer_complete, is_slo_met


def compare():
    by_id = {}
    for archive, keys in (
        ("gpu_paced", ("mixed511", "mixed512")),
        ("gpu_paced_remaining", "mixed"),
    ):
        for _, job, rows in read(Path("results") / archive, keys):
            for row in rows:
                pair = by_id.setdefault((job["seed"], row.request_id), {})
                if job["policy"] in pair:
                    raise ValueError("Duplicate run")
                pair[job["policy"]] = row
    if len(by_id) != 90:
        raise ValueError("Missing request")
    for (seed, rid), pair in sorted(by_id.items()):
        a, b = pair[V2], pair[V3]
        if a.workload_class != b.workload_class or a.arrival_time_s != b.arrival_time_s:
            raise ValueError("Unmatched input")
        yield dict(
            seed=seed,
            id=rid,
            cls=a.workload_class,
            changed=int(a.metadata["output_ids"] != b.metadata["output_ids"]),
            v2_pass=int(is_slo_met(a)),
            v3_pass=int(is_slo_met(b)),
            v2_complete=int(answer_complete(a)),
            v3_complete=int(answer_complete(b)),
            v2_reasoning=a.reasoning_tokens,
            v3_reasoning=b.reasoning_tokens,
            v2_visible_s=a.ttfat_s,
            v3_visible_s=b.ttfat_s,
        )


if __name__ == "__main__":
    write(Path("experiments/mixed_transitions.csv"), list(compare()))
