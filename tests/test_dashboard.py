import json
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

import pytest

from dashboard.server import Live, handler
from scripts.build_dashboard import standalone


def test_live_tail_and_completion(tmp_path):
    view = Live(tmp_path)
    assert view.snapshot()["status"] == "Waiting"
    clock = time.monotonic()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"config": dict(model="Qwen/Qwen3-4B", hidden="secret")})
    )
    line = json.dumps(dict(t=1, clock=clock, gpu=92, tokens=32, done=4, hits=3))
    metrics = tmp_path / "live.jsonl"
    metrics.write_text(line)
    assert not view.snapshot()["samples"]
    metrics.write_text(line + "\n")
    step = dict(
        event="step",
        monotonic_s=clock,
        step=3,
        num_running=4,
        num_waiting=8,
        kv_usage=0.45,
        token_limit=512,
        ready_decodes=["a", "b"],
        allocations={"a": 1, "c": 200},
    )
    (tmp_path / "trace.jsonl").write_text(json.dumps(step) + "\n")
    data = view.snapshot()
    assert data["status"] == "Live"
    assert data["samples"] == [[1, 92, 32, 4, 3]]
    assert data["steps"] == [[1, 3, 4, 8, 45, 1, 200, 512, 1, 0]]
    assert "secret" not in json.dumps(data)
    assert data == view.snapshot()
    (tmp_path / "summary.json").touch()
    assert view.snapshot()["status"] == "Finished"


def test_http_allowlist_and_telemetry(tmp_path):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(Live(tmp_path))) as http:
        t = threading.Thread(target=http.serve_forever, daemon=True)
        t.start()

        def fetch(path):
            with urlopen(f"http://127.0.0.1:{http.server_port}/{path}", timeout=3) as res:
                return res.read()

        try:
            assert b"Inference monitor" in fetch("")
            assert json.loads(fetch("live"))["status"] == "Waiting"
            with pytest.raises(HTTPError, match="404"):
                fetch("../manifest.json")
            (tmp_path / "live.jsonl").write_text(
                json.dumps(dict(t=1, clock=5, gpu=10, tokens=0, done=0, hits="<script>")) + "\n"
            )
            with pytest.raises(HTTPError, match="503"):
                fetch("live")
        finally:
            http.shutdown()
            t.join()


def test_offline_file_has_embedded_assets(tmp_path):
    target = tmp_path / "dashboard.html"
    standalone(target)
    html = target.read_text()
    assert "data:font/woff2" in html
    assert "<script src=" not in html
    assert "const DATA=" in html
    assert Path("LICENSE").read_text() in html
    assert "function benchmarks()" in html
    with ZipFile("docs/headroom-demo.zip") as z:
        assert z.namelist() == ["Headroom.html"]
        assert z.read("Headroom.html").decode() == html


def test_dashboard_matches_archived_runs():
    from scripts.build_dashboard import ROOT, build

    data = build()
    packaged = (ROOT / "data.js").read_text().removeprefix("const DATA=").removesuffix(";\n")
    assert data == json.loads(packaged)
    assert len(data["runs"]) == 10
    assert len(data["capacity"]) == 24
    assert len(data["sustained"]) == 9
    assert len(data["guarded"]) == 9
    assert all(int(row["n"]) == 3 * 72 * int(row["rate"]) for row in data["guarded"])
    for run in data["runs"]:
        assert run["samples"][-1][3] == (18 if run["policy"].startswith("mixed-") else 96)
        assert bool(run["steps"]) == (run["policy"] != "mixed-fcfs_async")
