from itertools import product

import numpy as np
import pytest

from benchmarks.reports.slack_report import paired


def test_exact_pairs():
    values = [-3, 1, 5, 7]
    expected = [np.mean(x) for x in product(values, repeat=4)]
    assert paired(values)["ci95"] == pytest.approx(
        np.quantile(expected, [0.025, 0.975], method="inverted_cdf")
    )
    assert paired([1] * 8)["sign_flip_p"] == 2 / 256
    assert paired([0] * 8)["sign_flip_p"] == 1
    with pytest.raises(ValueError):
        paired([1, float("nan")])


def test_combined_rejects_missing_duplicate_or_corrupt_trials(tmp_path, monkeypatch):
    import hashlib
    import json
    from zipfile import ZipFile

    from benchmarks.reports import slack_archives as archives

    jobs = {"a": {}, "b": {}}
    monkeypatch.setattr(archives, "plan", lambda _: jobs)
    monkeypatch.setattr(archives, "verify_campaign", lambda *args: None)
    roots = []
    for key in jobs:
        root = tmp_path / key
        roots.append(root)
        root.mkdir()
        archive = root / "artifacts.zip"
        with ZipFile(archive, "w") as z:
            z.writestr(key + "/data", key)
        ledger = dict(
            commit="frozen",
            jobs=jobs,
            finished=[key],
            sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        )
        (root / "usage.json").write_text(json.dumps(ledger))
    with archives.combined(roots) as result, ZipFile(result / "artifacts.zip") as z:
        assert z.namelist() == ["a/data", "b/data"]
    with pytest.raises(ValueError, match="Missing"), archives.combined(roots[:1]):
        pass
    with pytest.raises(ValueError, match="Duplicate"), archives.combined(roots * 2):
        pass
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"), archives.combined(roots):
        pass
