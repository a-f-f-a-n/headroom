"""Serve only bundled assets and numeric telemetry from one specified pilot."""

import argparse
import json
import math
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).parent
ASSETS = {
    "/": "text/html",
    "/app.js": "text/javascript",
    "/style.css": "text/css",
    "/data.js": "text/javascript",
    "/inter.woff2": "font/woff2",
    "/Inter-LICENSE.txt": "text/plain",
}


def numeric(row):
    if not all(v is None or type(v) in (int, float) and math.isfinite(v) for v in row):
        raise ValueError("Expected numeric telemetry")
    return row


def decision(event, start):
    ready = set(event["ready_decodes"])
    grants = event["allocations"]
    decoded = sum(1 for k in grants if k in ready)
    prompt = sum(n for k, n in grants.items() if k not in ready)
    return numeric(
        [
            round(event["monotonic_s"] - start, 4),
            event["step"],
            event["num_running"],
            event["num_waiting"],
            round(100 * event["kv_usage"], 2),
            decoded,
            prompt,
            event["token_limit"],
            len(ready) - decoded,
            event.get("backlog_ms", 0),
        ]
    )


class Tail:
    def __init__(self, path):
        self.path = path
        self.offset = 0

    def read(self):
        if not self.path.exists():
            return
        with self.path.open("rb") as f:
            f.seek(self.offset)
            while line := f.readline():
                if not line.endswith(b"\n"):
                    break
                self.offset = f.tell()
                yield json.loads(line)


class Live:
    def __init__(self, path):
        self.path = path
        self.metrics = Tail(path / "live.jsonl")
        self.trace = Tail(path / "trace.jsonl")
        self.samples = deque(maxlen=300)
        self.steps = deque(maxlen=6000)
        self.start = None
        self.lock = threading.Lock()
        self.config = None

    def snapshot(self):
        with self.lock:
            manifest = self.path / "manifest.json"
            if self.config is None and manifest.exists():
                self.config = json.loads(manifest.read_text())["config"]
            config = self.config or {}
            for item in self.metrics.read():
                if self.start is None:
                    self.start = item["clock"] - item["t"]
                self.samples.append(
                    numeric(
                        [
                            round(item["t"], 3),
                            item["gpu"],
                            item["tokens"],
                            item["done"],
                            item["hits"],
                        ]
                    )
                )
            if self.start is not None:
                for event in self.trace.read():
                    if event["event"] == "step" and event["monotonic_s"] >= self.start:
                        self.steps.append(decision(event, self.start))
            age = (
                math.inf
                if not self.samples
                else time.monotonic() - self.start - self.samples[-1][0]
            )
            status = "Waiting" if not self.samples else "Live" if age < 2 else "Stale"
            if (self.path / "summary.json").exists():
                expected = config.get("num_prompts")
                complete = expected is None or (self.samples and self.samples[-1][3] == expected)
                status = "Finished" if complete else "Partial"
            return dict(
                status=status,
                samples=list(self.samples),
                steps=list(self.steps),
                model=config.get("model", "").split("/")[-1],
                policy=config.get("policy_label", ""),
                asyncMode=config.get("async_scheduling", False),
                forced=config.get("fixed_output_length", False),
            )


def handler(live):
    class App(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/live":
                mime = "application/json"
                try:
                    data = json.dumps(live.snapshot() if live else None, allow_nan=False).encode()
                except (ValueError, KeyError, TypeError, OSError, OverflowError):
                    self.send_error(503, "Telemetry unavailable")
                    return
            elif path in ASSETS:
                mime = ASSETS[path]
                data = (ROOT / ("index.html" if path == "/" else path[1:])).read_bytes()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    return App


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", type=Path, help="Follow a local benchmarks.pilot output directory"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    with ThreadingHTTPServer(
        (args.host, args.port), handler(Live(args.live) if args.live else None)
    ) as server:
        print(f"Headroom dashboard → http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
