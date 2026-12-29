"""Self-contained interactive view of per-scenario seed means."""

import json
from pathlib import Path

from benchmarks.reports.mixed_report import MEASURES, ROOT, SCENARIOS, load
from benchmarks.simulation.replication import POLICIES, SEEDS


def build():
    data = load(ROOT / "replication.csv", SEEDS, POLICIES)
    cells = {}
    for i, (mix, rate, blocks) in enumerate(SCENARIOS):
        cells[f"{mix}-{rate}-{blocks}"] = {
            policy: dict(zip(MEASURES, arr[:, i].mean(axis=0).round(6), strict=True))
            for policy, arr in data.items()
        }
    page = Path(__file__).with_suffix(".html").read_text()
    return page.replace("__CELLS__", json.dumps(cells, separators=(",", ":")))


if __name__ == "__main__":
    (ROOT / "explorer.html").write_text(build())
