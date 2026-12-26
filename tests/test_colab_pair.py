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


@pytest.mark.parametrize(
    "fail",
    [
        None,
        "upload",
        "source",
        "install",
        "fcfs",
        "digest",
        "compare",
        "repeat",
        "ids",
        "samples",
        "commit",
    ],
)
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
        if cmd == "exec":
            code = kwargs["code"]
            compile(code, "test_cell", "exec")
            if fail == "source" and "extractall" in code:
                raise RuntimeError("source")
            if fail == "install" and code == pair.INSTALL:
                raise RuntimeError("install")
            if fail == "fcfs" and code in (pair.remote_policy("fcfs"), pair.ARCHIVE):
                raise RuntimeError("benchmark" if code != pair.ARCHIVE else "archive")
        if cmd == "exec" and "DIGEST=" in kwargs["code"]:
            return "DIGEST=" + ("0" * 64 if fail == "digest" else digest)
        if cmd == "download":
            Path(args[-1]).write_bytes(source.read_bytes())

    source = tmp_path / "fixture.zip"
    with zipfile.ZipFile(source, "w") as z:
        for p in pair.trials(True):
            manifest = dict(
                prompts=[dict(request_id="x" if fail == "ids" else "r")],
                config={"policy_label": pair.label(p)},
                gpu="T4",
                packages=[],
                revision="rev",
                commit="bad" if fail == "commit" else "b" * 40,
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
                    output_ids=[
                        2
                        if (fail == "compare" and p == "fcfs")
                        or (fail == "repeat" and p == "fcfs_repeat")
                        else 1
                    ],
                    finish_reason="stop",
                    answer_tokens=1,
                ),
            )
            z.writestr(p + "/manifest.json", json.dumps(manifest))
            z.writestr(
                p + "/summary.json",
                json.dumps(dict(metrics=dict(num_failed=0), gpu=dict(num_samples=1))),
            )
            z.writestr(
                p + "/gpu_samples.json",
                json.dumps([] if fail == "samples" else [dict(monotonic_s=1.0)]),
            )
            z.writestr(p + "/records.jsonl", json.dumps(row))
        z.writestr("fcfs_instrumented/trace.jsonl", "{}")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(pair, "snapshot", stage)
    monkeypatch.setattr(pair, "cli", invoke)
    if fail:
        with pytest.raises(RuntimeError, match="benchmark" if fail == "fcfs" else None):
            pair.run(tmp_path / "pilot", "T4", 0, repeat=True)
    else:
        pair.run(tmp_path / "pilot", "T4", 0, repeat=True)
    ledger = json.loads((tmp_path / "pilot/usage.json").read_text())
    assert ledger["stage"] == {
        None: "complete",
        "digest": "download",
        "compare": "verify",
        "repeat": "verify",
        "ids": "verify",
        "samples": "verify",
        "commit": "verify",
    }.get(fail, fail)
    assert ledger["stop_requested"]
    if fail in ("source", "install"):
        assert not any(cmd == "download" for cmd, _ in calls)
    if fail == "fcfs":
        assert ledger["partial_download_failed"]
    created = [args[1] for cmd, args in calls if cmd == "new"]
    stopped = [args[1] for cmd, args in calls if cmd == "stop"]
    assert len(created) == 1 and created == stopped
    assert calls[0][0] == "usage"


def test_separate_contents_and_kernel_roots(tmp_path, monkeypatch):
    kernel = tmp_path / "content"
    kernel.mkdir()
    monkeypatch.chdir(kernel)
    source = tmp_path / "pilot.zip"
    with zipfile.ZipFile(source, "w") as z:
        z.writestr("README.md", "source")
    Path("pilot.zip").write_bytes(b"unrelated upload")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setenv("HEADROOM_ARCHIVE_COMMIT", "")
    scope = {}
    setup = pair.remote_setup(digest, "a" * 40).replace("'/pilot.zip'", repr(str(source)))
    exec(setup, scope)
    assert Path("pilot/README.md").read_text() == "source"
    Path("pilot/runs").mkdir()
    Path("pilot/runs/result").write_bytes(b"output")
    exec(pair.ARCHIVE, scope)
    with zipfile.ZipFile(tmp_path / "artifacts.zip") as z:
        assert z.read("result") == b"output"
    assert not Path("artifacts.zip").exists()


def test_gpu_clock_without_power(monkeypatch):
    from headroom.profiling import gpu_monitor

    monkeypatch.setattr(gpu_monitor.shutil, "which", lambda _: "/fake/nvidia-smi")
    monkeypatch.setattr(
        gpu_monitor.subprocess, "check_output", lambda *a, **kw: "50, 200, 1000, N/A"
    )
    sample = gpu_monitor.GpuMonitor()._poll_once()
    assert sample.power_w is None and sample.utilization_pct == 50
    assert sample.monotonic_s is not None


def test_unavailable_gpu_preserves_failure(tmp_path, monkeypatch):
    def unavailable(cmd, *args, **kwargs):
        if cmd == "usage":
            return (
                "Current balance: 200.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"
            )
        if cmd == "new":
            raise RuntimeError("capacity unavailable")
        raise RuntimeError("runtime absent")

    monkeypatch.setattr(pair, "snapshot", lambda path: "a" * 40)
    monkeypatch.setattr(pair, "cli", unavailable)
    with pytest.raises(RuntimeError, match="capacity unavailable"):
        pair.run(tmp_path / "trial", "L4", 4)
    assert json.loads((tmp_path / "trial/usage.json").read_text())["confirmed_no_assignments"]
