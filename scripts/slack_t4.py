"""Bounded T4-only validation with remote progress markers and verified checkpoints."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.campaign import command, plan, verify_campaign
from scripts.colab_pair import INSTALL, cli, remote_setup, snapshot, usage


def timestamp():
    return datetime.now(UTC).isoformat()


def queue(jobs):
    commands = {
        k: command(k, v).replace("capture_output=True", "timeout=480,capture_output=True")
        for k, v in jobs.items()
    }
    return f"""
import threading,time,json
matrix={commands!r}
def checkpoint(done):
    target=source.with_name(f'part-{{len(done)}}.zip')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as arc:
        for key in done:
            for item in (Path('pilot/runs')/key).glob('*'):
                if item.is_file():
                    arc.write(item,key+'/'+item.name)
    sha=hashlib.sha256(target.read_bytes()).hexdigest()
    Path(f'/content/verified-{{len(done)}}-{{sha}}').touch()

def execute_matrix():
    done=[]
    current='install'
    start=time.monotonic()
    try:
        exec({INSTALL!r},globals())
        for key,cmd in matrix.items():
            current=key
            if time.monotonic()-start>4700:
                raise TimeoutError()
            Path('/content/started-'+key).touch()
            exec(cmd,globals())
            done.append(key)
            if len(done)%6==0 or len(done)==len(matrix):
                checkpoint(done)
    except Exception:
        if done:
            checkpoint(done)
        Path('/content/failed-'+current).touch()
        return
    Path('/content/completed-matrix').touch()
if not globals().get('matrix_launched',False):
    matrix_launched=True
    Path('/content/started-install').touch()
    threading.Thread(target=execute_matrix,daemon=True).start()
print("queued")
"""


def gate():
    with Path("experiments/slack_check_summary.csv").open() as f:
        base, winner = csv.DictReader(f)
    if (winner["cap"], winner["debt"], winner["eligible"]) != ("560", "25", "True") or not (
        float(winner["ttft"]) < float(base["ttft"])
        and float(winner["tpot"]) < float(base["tpot"])
        and float(winner["goodput"]) > float(base["goodput"])
    ):
        raise ValueError("CPU promotion failed")


def run(root, spent):
    gate()
    jobs = plan("slack")
    root.mkdir(parents=True, exist_ok=False)
    source = root / "pilot.zip"
    commit = snapshot(source)
    before, rate = usage()
    if rate or not 0 <= spent < 6 or min(before - 40, 6 - spent) < 1:
        raise RuntimeError("Check balance and concurrent sessions")
    name = "headroom-" + uuid.uuid4().hex[:12]
    session = ["-s", name]
    data = dict(
        session=name,
        commit=commit,
        before=before,
        prior_phase_cu=spent,
        started=timestamp(),
        gpu="T4",
        jobs=jobs,
        finished=[],
    )

    def save(stage):
        data["stage"] = stage
        (root / "usage.json").write_text(json.dumps(data, indent=2))
        print(timestamp(), stage, len(data["finished"]), flush=True)

    save("allocate")
    start = time.monotonic()
    try:
        cli("new", *session, "--gpu", "T4", timeout=240)
        balance, rate = usage()
        for _ in range(4):
            if rate:
                break
            time.sleep(4)
            balance, rate = usage()
        if not rate:
            raise RuntimeError("Unknown usage")
        deadline = start + min(5400, 0.8 * min(6 - spent, balance - 40) * 3600 / rate)
        data.update(hourly_rate=rate, time_limit_s=deadline - start)
        if deadline - time.monotonic() < 600:
            raise RuntimeError("Insufficient headroom")
        save("upload")
        cli("upload", *session, str(source), "pilot.zip")
        launch = remote_setup(hashlib.sha256(source.read_bytes()).hexdigest(), commit) + queue(jobs)
        last = ""
        while time.monotonic() < deadline - 300:
            try:
                listing = cli("ls", *session, "content", timeout=25)
                if "started-install" not in listing:
                    save("launch")
                    cli("exec", *session, code=launch, timeout=45)
                    time.sleep(8)
                    continue
                current = next((k for k in reversed(jobs) if "started-" + k in listing), "install")
                if current != last:
                    save(current)
                    last = current
                markers = re.findall(r"verified-(\d+)-([a-f0-9]{64})", listing)
                if markers:
                    n, digest = max((int(n), h) for n, h in markers)
                    if n > len(data["finished"]):
                        target = root / "part.tmp"
                        cli("download", *session, f"part-{n}.zip", str(target), timeout=100)
                        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                            raise RuntimeError("Digest mismatch")
                        subset = {k: jobs[k] for k in list(jobs)[:n]}
                        verify_campaign(target, subset, commit)
                        target.replace(root / "artifacts.zip")
                        data.update(sha256=digest, finished=list(subset))
                        save("checkpoint")
                if len(data["finished"]) == len(jobs):
                    save("complete")
                    return
                if "failed-" in listing:
                    save(next(x for x in listing.split() if x.startswith("failed-")))
                    raise ValueError("Remote trial failed")
            except (subprocess.TimeoutExpired, RuntimeError) as exc:
                print(timestamp(), type(exc).__name__, flush=True)
            time.sleep(18)
        raise TimeoutError("Reserved time for cleanup")
    finally:
        for _ in range(3):
            try:
                cli("stop", *session, timeout=45)
                data["stop_requested"] = True
                break
            except (RuntimeError, subprocess.TimeoutExpired):
                continue
        data["ended"] = timestamp()
        save(data["stage"])
        data["after"], data["rate_after"] = usage()
        save(data["stage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--spent", type=float, required=True)
    args = parser.parse_args()
    run(args.root, args.spent)
