import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts import colab_pair as pair


def test_budget():
    assert pair.budget(120, (120, 2), 0) == 1800
    assert pair.budget(120, (120, 4), 24) == 600
    for current, spent in [((120, 0), 0), ((39, 2), 0), ((119, 2), 24)]:
        with pytest.raises(RuntimeError):
            pair.budget(120, current, spent)


@pytest.mark.parametrize("fail", [None, "upload", "digest", "compare"])
def test_session_cleanup(tmp_path, monkeypatch, fail):
    calls = []

    def stage(out):
        out.write_bytes(b"test")
        return "b" * 40

    def invoke(cmd, *args, **kwargs):
        calls.append((cmd, args))
        if cmd == "usage":
            return "Current balance: 100.00 compute units\nUsage rate: 1.00/hr"
        if cmd == fail:
            raise RuntimeError(cmd)
        if cmd == "exec" and "DIGEST=" in kwargs["code"]:
            return "DIGEST=" + ("0" * 64 if fail == "digest" else digest)
        if cmd == "download":
            Path(args[-1]).write_bytes(source.read_bytes())

    source = tmp_path / "fixture.zip"
    with zipfile.ZipFile(source, "w") as z:
        for p in ("fcfs", "fcfs_instrumented"):
            manifest = dict(
                prompts=["test"],
                config={},
                gpu="T4",
                packages=[],
                revision="rev",
                commit="commit",
                template="template",
            )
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
                metadata=dict(
                    output_ids=[2 if fail == "compare" and p == "fcfs" else 1],
                    finish_reason="stop",
                    answer_tokens=1,
                ),
            )
            z.writestr(p + "/manifest.json", json.dumps(manifest))
            z.writestr(p + "/summary.json", json.dumps(dict(metrics=dict(num_failed=0))))
            z.writestr(p + "/records.jsonl", json.dumps(row))
        z.writestr("fcfs_instrumented/trace.jsonl", "{}")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(pair, "snapshot", stage)
    monkeypatch.setattr(pair, "cli", invoke)
    if fail:
        with pytest.raises(RuntimeError):
            pair.run(tmp_path / "pilot", "T4", 0)
    else:
        pair.run(tmp_path / "pilot", "T4", 0)
    created = [args[1] for cmd, args in calls if cmd == "new"]
    stopped = [args[1] for cmd, args in calls if cmd == "stop"]
    assert len(created) == 1 and created == stopped
    assert calls[0][0] == "usage"
