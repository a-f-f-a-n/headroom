from benchmarks.campaign import command, plan
from headroom.engine.vllm_runner import VLLMRunConfig, _build_prompts


def test_controls():
    jobs = plan("controls")
    assert len(jobs) == 6
    for k, v in jobs.items():
        compile(command(k, v), k, "exec")
        if k.startswith("serial"):
            assert v["seqs"] == 1 and v["policy"] == "fcfs"
    rows = _build_prompts(VLLMRunConfig(fixed_output_length=True, num_prompts=12))
    assert all(r["ignore_eos"] for r in rows)
