import json

import pytest

from benchmarks.campaign import plan
from benchmarks.device_profile import fit
from headroom.engine.inflight import InflightGuard
from headroom.engine.vllm_runner import VLLMRunConfig, _build_prompts
from headroom.workloads.capacity import A100_RATES


def test_profile_monotone_and_opt_in(tmp_path, monkeypatch):
    data = "matched,decoders,prompt,gap_ms\nTrue,1,32,5\nTrue,1,64,4\nTrue,1,128,8\nFalse,1,64,999"
    table = fit(data)
    curve = table["costs"][0]
    assert sorted(curve) == curve and curve[4] == 8
    with pytest.raises(ValueError):
        fit(data.replace("True", "False"))
    path = tmp_path / "test.json"
    path.write_text(json.dumps(table))
    monkeypatch.setenv("HEADROOM_STEP_PROFILE", str(path))
    assert InflightGuard().cost.predict(128, 1, 0) == 8
    monkeypatch.delenv("HEADROOM_STEP_PROFILE")
    assert InflightGuard().profile is None


def test_a100_design():
    jobs = plan("a100")
    assert len(jobs) == 18
    for first in (1701, 1702):
        for slot in range(3):
            variants = [jobs[f"cap{seed}-{slot}"] for seed in range(first, first + 6, 2)]
            assert len({(j["policy"], j.get("calibrate")) for j in variants}) == 3
            assert len({j["model"] for j in variants}) == 1
    prompts = _build_prompts(VLLMRunConfig(workload_mode="a100", num_prompts=432, seed=1701))
    for rate in A100_RATES:
        assert sum(p["regime_phase"] == str(rate) for p in prompts) == 48


def test_transfer_devices_share_design_but_enforce_hardware():
    from benchmarks.campaign import command, matches_device

    for gpu, name in (("l4", "NVIDIA L4"), ("g4", "NVIDIA RTX PRO 6000 Blackwell Server Edition")):
        jobs = plan(gpu)
        for key, job in jobs.items():
            assert job == dict(plan("a100")[key], device=gpu.upper())
            assert "--device" not in command(key, job)
            assert matches_device(job["device"], name)
            assert not matches_device(job["device"], "Tesla T4")
