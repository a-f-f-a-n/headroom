import json
from zipfile import ZipFile

import pytest

from benchmarks.simulation.service_windows import workload
from benchmarks.validate_host import check, commands


def test_saved_pair_and_mismatched_controls(tmp_path):
    with ZipFile("results/gpu_capf/artifacts.zip") as z:
        for i in range(2):
            for file in ["manifest.json", "records.jsonl"]:
                z.extract(f"cap1631-{i}/{file}", tmp_path)
    left, right = [tmp_path / f"cap1631-{i}" for i in range(2)]
    report = check(left, right)
    assert report["changed_outputs"] == 4
    assert report["policies"]["fcfs"]["hits"] == 9
    assert report["policies"]["guarded_v4_table"]["hits"] == 14
    path = right / "manifest.json"
    data = json.loads(path.read_text())
    data["gpu"] = "other"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Different inputs"):
        check(left, right)


def test_trace_pair(tmp_path):
    jobs = list(commands(tmp_path, "burst", "1.7B", 24, 2, 12, 960))
    assert len(jobs) == 2
    assert all("--async-scheduling" in job and "--fixed" in job for job in jobs)
    specs = list(workload("azure", 1, 2))
    assert len(specs) == 60
    assert {s.e2e_slo_s for s in specs} == {5, 22}
    assert all((s.prompt_tokens >= 1024) == (s.workload_class == "long_context") for s in specs)
