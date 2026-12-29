"""Validate checkpoint provenance before pooling interrupted T4 triplets."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from benchmarks.campaign import plan, verify_campaign


@contextmanager
def combined(roots):
    expected = plan("slack")
    finished = {}
    commit = None
    with TemporaryDirectory() as directory:
        root = Path(directory)
        archive = root / "artifacts.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as dest:
            for source in roots:
                ledger = json.loads((source / "usage.json").read_text())
                commit = commit or ledger["commit"]
                if commit != ledger["commit"]:
                    raise ValueError("Different source snapshots")
                path = source / "artifacts.zip"
                if hashlib.sha256(path.read_bytes()).hexdigest() != ledger["sha256"]:
                    raise ValueError("Checkpoint digest mismatch")
                keys = ledger["finished"]
                jobs = {k: ledger["jobs"][k] for k in keys}
                if len(keys) != len(jobs) or jobs.keys() & finished.keys():
                    raise ValueError("Duplicate trial")
                verify_campaign(path, jobs, commit)
                with ZipFile(path) as z:
                    for name in z.namelist():
                        if name.split("/")[0] not in jobs:
                            raise ValueError("Unexpected trial")
                        dest.writestr(name, z.read(name))
                finished.update(jobs)
        if finished != expected:
            raise ValueError("Missing or changed triplets")
        verify_campaign(archive, expected, commit)
        (root / "usage.json").write_text(
            json.dumps(
                dict(
                    stage="complete",
                    commit=commit,
                    jobs=expected,
                    finished=list(expected),
                    sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                )
            )
        )
        yield root


def sources():
    return [Path("results/gpu_slack"), Path("results/gpu_slack_retry")]
