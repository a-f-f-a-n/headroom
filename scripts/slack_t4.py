"""Bounded GPU validation with remote progress markers and verified checkpoints."""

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

PHASE_CAMPAIGNS = ("phase_t4", "overload")
GROUPED = (*PHASE_CAMPAIGNS, "ladder", "capacity", "sustained", "admission", "guarded_sustained", "a100", "l4", "g4")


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
            try:
                exec(cmd,globals())
            except Exception as exc:
                directory=Path('pilot/runs')/key
                directory.mkdir(parents=True,exist_ok=True)
                lines=getattr(exc,'stderr','') or ''
                errors=[line[:200] for line in lines.splitlines() if 'Error:' in line and not re.search('token|auth|secret|password|https?',line,re.I)]
                (directory/'failure.json').write_text(json.dumps(dict(kind=type(exc).__name__, errors=errors[-5:])))
                if not key.startswith(('ladder','control1501','probe','cap16','cap17','cap18','cap19')):
                    raise
            done.append(key)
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


def split_ladder(jobs, groups):
    available = {key.rsplit("-", 1)[0] for key in jobs}
    if not groups or not set(groups) <= available:
        raise ValueError("Select existing full seed groups or probe")
    return {k: v for k, v in jobs.items() if k.rsplit("-", 1)[0] in groups}


def run(root, spent, resume=None, campaign="slack", groups=None):
    if campaign == "slack":
        gate()
    jobs = plan(campaign)
    if groups:
        if campaign not in GROUPED:
            raise ValueError("Select complete seed groups")
        jobs = split_ladder(jobs, groups)
    root.mkdir(parents=True, exist_ok=False)
    source = root / "pilot.zip"
    commit = snapshot(source)
    if resume:
        previous = json.loads((resume / "usage.json").read_text())
        archive = resume / "artifacts.zip"
        if (
            previous["commit"] != commit
            or previous["jobs"] != jobs
            or hashlib.sha256(archive.read_bytes()).hexdigest() != previous["sha256"]
        ):
            raise ValueError("Unexpected source, plan or checkpoint")
        done = {
            key: jobs[key] for key in previous["finished"] if key not in previous.get("errors", [])
        }
        verify_campaign(archive, done, commit)
        if campaign in GROUPED:
            for key in list(done):
                group = key.rsplit("-", 1)[0]
                if any(k not in done for k in jobs if k.rsplit("-", 1)[0] == group):
                    del done[key]
        jobs = {k: v for k, v in jobs.items() if k not in done}
        if not jobs:
            raise ValueError("All trials are complete")
        spent = max(spent, previous["prior_phase_cu"] + previous["before"] - previous["after"])
    before, rate = usage()
    # Four short pilots fit in a smaller allocation. Keep the rate-based
    # shutdown deadline, cleanup buffer, total cap and reserve unchanged.
    minimum = 0.55 if campaign == "admission" else 1
    cap = 2.5 if campaign == "guarded_sustained" else 6
    gpu = campaign.upper() if campaign in ("a100", "l4", "g4") else "T4"
    if gpu != "T4" or campaign in PHASE_CAMPAIGNS:
        cap = 17.75
        minimum = 0.8 if campaign == "overload" and groups else 2
    if campaign in PHASE_CAMPAIGNS and rate:
        sessions = cli("sessions")
        if rate > 0.30 or sessions.count("Hardware:") != 1 or "Hardware: CPU" not in sessions:
            raise RuntimeError("Unexpected concurrent assignment")
    if (rate and campaign not in PHASE_CAMPAIGNS and not (gpu != "T4" and rate <= 0.08)) or not 0 <= spent < cap or min(before - 40, cap - spent) < minimum:
        raise RuntimeError("Check balance and concurrent sessions")
    name = "headroom-" + uuid.uuid4().hex[:12]
    session = ["-s", name]
    data = dict(
        session=name,
        commit=commit,
        before=before,
        prior_phase_cu=spent,
        phase_limit_cu=cap,
        started=timestamp(),
        gpu=gpu,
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
        baseline_rate = rate
        cli("new", *session, "--gpu", gpu, timeout=240)
        balance, rate = usage()
        for _ in range(4):
            if rate > baseline_rate:
                break
            time.sleep(4)
            balance, rate = usage()
        if rate <= baseline_rate:
            raise RuntimeError("Unknown usage")
        deadline = start + min(5400, 0.8 * min(cap - spent, balance - 40) * 3600 / rate)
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
                        if campaign in GROUPED:
                            import zipfile

                            with zipfile.ZipFile(target) as z:
                                data["errors"] = [
                                    k for k in subset if k + "/failure.json" in z.namelist()
                                ]
                            subset = {k: v for k, v in subset.items() if k not in data["errors"]}
                        verify_campaign(target, subset, commit)
                        target.replace(root / "artifacts.zip")
                        data.update(sha256=digest, finished=list(jobs)[:n])
                        save("checkpoint")
                if len(data["finished"]) == len(jobs):
                    save("complete")
                    return
                if "failed-" in listing:
                    save(next(x for x in listing.split() if x.startswith("failed-")))
                    raise ValueError("Remote trial failed")
            except (subprocess.TimeoutExpired, RuntimeError) as exc:
                if isinstance(exc, RuntimeError) and "ls failed" in str(exc):
                    if usage()[1] <= baseline_rate:
                        raise RuntimeError("Assignment ended") from exc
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
    parser.add_argument("--resume", type=Path, help="Previous verified checkpoint directory")
    parser.add_argument(
        "--campaign",
        choices=["slack", *GROUPED],
        default="slack",
    )
    parser.add_argument("--groups", nargs="+", help="Complete groups, e.g. ladder1502 ladder1503")
    args = parser.parse_args()
    run(args.root, args.spent, args.resume, args.campaign, args.groups)
