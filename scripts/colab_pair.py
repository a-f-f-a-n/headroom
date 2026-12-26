"""Bounded Colab CLI pilot. Invoke explicitly from a clean checkout."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from benchmarks.pilot import compare


def cli(*args, timeout=90, code=None):
    result = subprocess.run(
        ["colab", *args], input=code or "", capture_output=True, text=True, timeout=timeout
    )
    if result.returncode:
        # Avoid including OAuth URLs, credentials or remote stdout in exceptions.
        raise RuntimeError(f"Colab {args[0]} failed (exit {result.returncode})")
    return result.stdout


def usage():
    text = cli("usage")
    balance = re.search(r"Current balance: ([0-9.]+) compute units", text)
    rate = re.search(r"Usage rate: ([0-9.]+)/hr", text)
    if not balance or not rate:
        raise RuntimeError("No reliable CU measurement")
    return float(balance[1]), float(rate[1])


def budget(before, current, spent):
    available = min(25 - spent - max(0, before - current[0]), current[0] - 40)
    if available <= 0 or current[1] <= 0:
        raise RuntimeError("Insufficient balance or unknown consumption rate")
    # Account-wide rate is deliberately conservative. Leave two minutes for cleanup.
    seconds = min(1800, int(available / current[1] * 3600 * 0.8) - 120)
    if seconds < 180:
        raise RuntimeError("Insufficient runtime for safe pilot")
    return seconds


def snapshot(out):
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise RuntimeError("Commit source before staging")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            f"--output={out}",
            commit,
            "headroom",
            "benchmarks",
            "configs/qwen3_revisions.json",
            "pyproject.toml",
            "README.md",
        ],
        check=True,
    )
    return commit


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Download digest mismatch")
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise RuntimeError("Corrupt pilot archive")
        for policy in ("fcfs", "fcfs_instrumented"):
            manifest = json.loads(z.read(f"{policy}/manifest.json"))
            summary = json.loads(z.read(f"{policy}/summary.json"))
            records = z.read(f"{policy}/records.jsonl").splitlines()
            if (
                not records
                or len(records) != len(manifest["prompts"])
                or summary["metrics"]["num_failed"]
            ):
                raise RuntimeError("Incomplete pilot")
        if not z.getinfo("fcfs_instrumented/trace.jsonl").file_size:
            raise RuntimeError("Missing scheduler trace")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for policy in ("fcfs", "fcfs_instrumented"):
                (root / policy).mkdir()
                for name in ("manifest.json", "records.jsonl"):
                    (root / policy / name).write_bytes(z.read(f"{policy}/{name}"))
            mismatches = compare(root / "fcfs", root / "fcfs_instrumented")
            if mismatches:
                raise RuntimeError(f"Output divergence on {len(mismatches)} requests")


def run(directory, gpu, spent):
    if not 0 <= spent < 25 or gpu not in ("T4", "L4"):
        raise ValueError("Invalid prior spend or GPU")
    directory.mkdir(parents=True, exist_ok=False)
    source = directory / "pilot.zip"
    commit = snapshot(source)
    before, _ = usage()
    if min(before - 40, 25 - spent) < 1:
        raise RuntimeError("Less than one CU available for pilot")
    name = "headroom-" + uuid.uuid4().hex[:12]
    print(f"Starting {name} at {before} CU", flush=True)
    session = ["-s", name]
    log = dict(session=name, commit=commit, gpu=gpu, before=before, prior_spend=spent)
    record = directory / "usage.json"
    record.write_text(json.dumps(log, indent=2))
    try:
        cli("new", *session, "--gpu", gpu)
        current = usage()
        for _ in range(3):
            if current[1] > 0:
                break
            time.sleep(5)
            current = usage()
        duration = budget(before, current, spent)
        log.update(hourly_rate=current[1], time_limit_s=duration)
        deadline = time.monotonic() + duration
        cli("upload", *session, str(source), "pilot.zip")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        remote = f"""
import os,sys,hashlib,subprocess,zipfile,shutil
from pathlib import Path
assert hashlib.sha256(Path('pilot.zip').read_bytes()).hexdigest() == '{digest}'
with zipfile.ZipFile('pilot.zip') as z:
    z.extractall('pilot')
os.environ['HEADROOM_ARCHIVE_COMMIT']='{commit}'
try:
    subprocess.run([sys.executable,'-m','pip','install','-q','vllm==0.35.0','transformers==5.16.1'],check=True)
    for p in ('fcfs','fcfs_instrumented'):
        subprocess.run([sys.executable,'-m','benchmarks.pilot','--policy',p,'--output','runs/'+p],cwd='pilot',check=True)
finally:
    if Path('pilot/runs').is_dir():
        shutil.make_archive('artifacts','zip','pilot/runs')
"""
        try:
            compile(remote, "pilot", "exec")
            cli(
                "exec",
                *session,
                "--timeout",
                "0",
                code=remote,
                timeout=max(1, deadline - time.monotonic()),
            )
        finally:
            code = "import hashlib,pathlib;print('DIGEST='+hashlib.sha256(pathlib.Path('artifacts.zip').read_bytes()).hexdigest())"
            output = cli("exec", *session, code=code, timeout=30)
            match = re.search(r"DIGEST=([a-f0-9]{64})", output)
            if not match:
                raise RuntimeError("Missing artifact digest")
            target = directory / "artifacts.zip"
            cli("download", *session, "artifacts.zip", str(target), timeout=60)
            verify(target, match[1])
            log["sha256"] = match[1]
    finally:
        try:
            try:
                cli("stop", *session)
            except (RuntimeError, subprocess.TimeoutExpired):
                cli("stop", *session)
            log["stop_requested"] = True
            log["after"] = usage()[0]
        finally:
            record.write_text(json.dumps(log, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=["T4", "L4"], default="T4")
    parser.add_argument(
        "--spent", required=True, type=float, help="Prior follow-up CU including other sessions"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.output, args.gpu, args.spent)


if __name__ == "__main__":
    main()
