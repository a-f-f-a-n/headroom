"""Bounded Colab CLI pilot. Invoke explicitly from a clean checkout."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from benchmarks.campaign import command, plan, verify_campaign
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


def budget(before, current, spent, ceiling=1800):
    available = min(25 - spent - max(0, before - current[0]), current[0] - 40)
    if available <= 0 or current[1] <= 0:
        raise RuntimeError("Insufficient balance or unknown consumption rate")
    # Account-wide rate is deliberately conservative. Leave two minutes for cleanup.
    seconds = min(ceiling, int(available / current[1] * 3600 * 0.8) - 120)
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
            "configs/transfer.csv",
            "pyproject.toml",
            "README.md",
            "LICENSE",
        ],
        check=True,
    )
    return commit


class OutputDivergence(RuntimeError):
    """The transfer and configuration checks passed but generation differed."""


def trials(repeat):
    return ("fcfs", "fcfs_instrumented") + (("fcfs_repeat",) if repeat else ())


def label(trial):
    return "fcfs" if trial == "fcfs_repeat" else trial


def verify(path, digest, commit, repeat=False):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Download digest mismatch")
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise RuntimeError("Corrupt pilot archive")
        for policy in trials(repeat):
            manifest = json.loads(z.read(f"{policy}/manifest.json"))
            summary = json.loads(z.read(f"{policy}/summary.json"))
            records = [json.loads(line) for line in z.read(f"{policy}/records.jsonl").splitlines()]
            samples = json.loads(z.read(f"{policy}/gpu_samples.json"))
            stamps = [s["monotonic_s"] for s in samples]
            if (
                not stamps
                or len(stamps) != summary["gpu"]["num_samples"]
                or not all(math.isfinite(t) for t in stamps)
                or any(b <= a for a, b in zip(stamps, stamps[1:], strict=False))
            ):
                raise RuntimeError("Missing or inconsistent GPU sampling")
            if manifest["commit"] != commit or manifest["config"]["policy_label"] != label(policy):
                raise RuntimeError("Unexpected source or policy")
            if (
                not records
                or len(records) != len(manifest["prompts"])
                or {r["request_id"] for r in records}
                != {p["request_id"] for p in manifest["prompts"]}
                or any(r["output_tokens"] != len(r["metadata"]["output_ids"]) for r in records)
                or summary["metrics"]["num_failed"]
            ):
                raise RuntimeError("Incomplete pilot")
        if not z.getinfo("fcfs_instrumented/trace.jsonl").file_size:
            raise RuntimeError("Missing scheduler trace")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for policy in trials(repeat):
                (root / policy).mkdir()
                for name in ("manifest.json", "records.jsonl"):
                    (root / policy / name).write_bytes(z.read(f"{policy}/{name}"))
            mismatches = {
                trial: compare(root / "fcfs", root / trial) for trial in trials(repeat)[1:]
            }
            if any(mismatches.values()):
                counts = {k: len(v) for k, v in mismatches.items()}
                raise OutputDivergence(f"Output divergence vs stock {counts}")


def remote_setup(digest, commit):
    # Colab's Contents API can be rooted at / while the kernel starts in /content.
    # Keep the archive beside the uploaded source so both CLI paths stay relative.
    return f"""
import os, sys, hashlib, subprocess, zipfile, shutil
from pathlib import Path
source = next((p for p in (Path('/pilot.zip'), Path('/content/pilot.zip'),
              Path.cwd() / 'pilot.zip') if p.is_file() and
              hashlib.sha256(p.read_bytes()).hexdigest() == '{digest}'), None)
if source is None:
    raise RuntimeError('Cannot locate verified upload')
with zipfile.ZipFile(source) as z:
    z.extractall('pilot')
os.environ['HEADROOM_ARCHIVE_COMMIT']='{commit}'
"""


INSTALL = r"""
import re
print('Python', sys.version_info[:3], 'free MiB', shutil.disk_usage('.').free // 2**20)
result = subprocess.run([sys.executable, '-m', 'pip', '--isolated', 'install',
                         '--no-cache-dir', '-q', 'vllm==0.35.0', 'transformers==5.25.1'],
                        capture_output=True, text=True)
if result.returncode:
    for line in result.stderr.splitlines()[-30:]:
        if line.startswith('ERROR:') and not re.search('token|secret|auth|password', line, re.I):
            print(re.sub(r'https?://\S+', '[url]', line)[:400])
    result.check_returncode()
"""


def remote_policy(policy):
    return f"""
subprocess.run([sys.executable, '-m', 'benchmarks.pilot', '--policy', {label(policy)!r},
                '--output', 'runs/' + {policy!r}], cwd='pilot', check=True)
"""


ARCHIVE = """
archive = source.with_name('artifacts.zip')
shutil.make_archive(str(archive.with_suffix('')), 'zip', 'pilot/runs')
print('DIGEST=' + hashlib.sha256(archive.read_bytes()).hexdigest())
"""


def run(directory, gpu, spent, repeat=False, campaign=None):
    jobs = plan(campaign) if campaign else {}
    if not 0 <= spent < 25 or gpu not in ("T4", "L4"):
        raise ValueError("Invalid prior spend or GPU")
    directory.mkdir(parents=True, exist_ok=False)
    source = directory / "pilot.zip"
    commit = snapshot(source)
    before, active = usage()
    if jobs and active:
        raise RuntimeError("Wait for other runtimes before a campaign")
    if min(before - 40, 25 - spent) < 1:
        raise RuntimeError("Less than one CU available for pilot")
    name = "headroom-" + uuid.uuid4().hex[:12]
    print(f"Starting {name} at {before} CU", flush=True)
    session = ["-s", name]
    log = dict(
        session=name, commit=commit, gpu=gpu, before=before, prior_spend=spent, stage="allocate"
    )
    if jobs:
        log.update(campaign=campaign, jobs=jobs)
    record = directory / "usage.json"
    record.write_text(json.dumps(log, indent=2))
    try:
        # The official CLI can spend 70 seconds in assignment backoff alone.
        cli("new", *session, "--gpu", gpu, timeout=240)
        log["stage"] = "assigned"
        current = usage()
        for _ in range(3):
            if current[1] > 0:
                break
            time.sleep(5)
            current = usage()
        ceiling = (
            3600
            if campaign
            in (
                "v4_transfer",
                "regression",
                "primary",
                "generalization",
                "followup",
                "boundary",
                "sizes",
                "diagnostics",
            )
            else 1800
        )
        duration = budget(before, current, spent, ceiling)
        log.update(hourly_rate=current[1], time_limit_s=duration)
        deadline = time.monotonic() + duration
        log["stage"] = "upload"
        cli("upload", *session, str(source), "pilot.zip")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        log["stage"] = "source"
        remote = remote_setup(digest, commit)
        cli("exec", *session, code=remote, timeout=60)
        target = directory / "artifacts.zip"

        def collect():
            try:
                output = cli("exec", *session, code=ARCHIVE, timeout=120)
            except subprocess.TimeoutExpired:
                output = cli("exec", *session, code=ARCHIVE, timeout=120)
            match = re.search(r"DIGEST=([a-f0-9]{64})", output)
            if not match:
                raise RuntimeError("Missing artifact digest")
            cli("download", *session, "artifacts.zip", str(target), timeout=60)
            if hashlib.sha256(target.read_bytes()).hexdigest() != match[1]:
                raise RuntimeError("Download digest mismatch")
            log["sha256"] = match[1]

        def execute(stage, code):
            log["stage"] = stage
            record.write_text(json.dumps(log, indent=2))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Pilot deadline reached")
            cli("exec", *session, "--timeout", "0", code=code, timeout=remaining)

        execute("install", INSTALL)
        try:
            completed = {}
            for policy in jobs or trials(repeat):
                if jobs and completed and len(completed) % 6 == 0:
                    collect()
                    verify_campaign(target, completed, commit)
                    remaining = budget(before, usage(), spent, ceiling)
                    deadline = min(deadline, time.monotonic() + remaining)
                if jobs and time.monotonic() + 100 > deadline:
                    raise RuntimeError("Closing before the campaign time limit")
                execute(policy, command(policy, jobs[policy]) if jobs else remote_policy(policy))
                if jobs:
                    completed[policy] = jobs[policy]
                    log["finished"] = list(completed)
        except (RuntimeError, subprocess.TimeoutExpired, TimeoutError):
            try:
                collect()
                if jobs and completed:
                    verify_campaign(target, completed, commit)
            except (RuntimeError, subprocess.TimeoutExpired):
                log["partial_download_failed"] = True
            raise
        log["stage"] = "download"
        collect()
        log["stage"] = "verify"
        if jobs:
            verify_campaign(target, jobs, commit)
        else:
            verify(target, log["sha256"], commit, repeat)
        log["stage"] = "complete"
    finally:
        try:
            try:
                cli("stop", *session)
            except (RuntimeError, subprocess.TimeoutExpired):
                if log["stage"] == "allocate" and re.search(
                    r"Active assignments: 0\b", cli("usage")
                ):
                    log["confirmed_no_assignments"] = True
                else:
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
    parser.add_argument("--repeat-stock", action="store_true")
    parser.add_argument("--campaign")
    args = parser.parse_args()
    run(args.output, args.gpu, args.spent, args.repeat_stock, args.campaign)


if __name__ == "__main__":
    main()
