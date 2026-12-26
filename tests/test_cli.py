import json
import subprocess

import pytest

from benchmarks.pilot import compare


def test_report(tmp_path):
    out = tmp_path / "run"
    subprocess.run(
        [
            "headroom",
            "simulate",
            "--output",
            str(out),
            "--requests",
            "4",
            "--policies",
            "fcfs",
            "nested_wait",
        ],
        check=True,
    )
    report = tmp_path / "demo.html"
    subprocess.run(
        [
            "headroom",
            "visualize",
            str(out / "fcfs"),
            str(out / "nested_wait"),
            "--output",
            str(report),
        ],
        check=True,
    )
    html = report.read_text()
    assert html.count("<details ") == 8
    assert "KV samples" in html and "Policy history" in html and "first_output" in html


def test_comparison(tmp_path):
    def save(name, ids, seed):
        p = tmp_path / name
        p.mkdir(exist_ok=True)
        m = dict(
            prompts=["a"],
            config=dict(seed=seed),
            gpu="T4",
            packages=[],
            revision="rev",
            commit="commit",
            template="template",
        )
        (p / "manifest.json").write_text(json.dumps(m))
        row = dict(
            request_id="r",
            workload_class="interactive",
            arrival_time_s=0,
            prompt_tokens=1,
            cached_prefix_tokens=0,
            output_tokens=1,
            reasoning_tokens=0,
            first_scheduled_time_s=0,
            first_token_time_s=0.1,
            first_answer_token_time_s=0.1,
            completion_time_s=0.1,
            metadata=dict(output_ids=ids, finish_reason="stop", answer_tokens=1),
        )
        (p / "records.jsonl").write_text(json.dumps(row))
        return p

    left = save("a", [1], 4)
    assert compare(left, save("b", [1], 4)) == []
    assert compare(left, save("b", [2], 4)) == ["r"]
    with pytest.raises(ValueError):
        compare(left, save("b", [1], 5))
