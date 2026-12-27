from collections import Counter
from types import SimpleNamespace

from benchmarks.campaign import plan
from headroom.engine.vllm_runner import VLLMRunConfig, _build_prompts
from headroom.engine.vllm_scheduler import OnlineEngineTelemetry, paced_limit


def test_paced_limit():
    speeds = OnlineEngineTelemetry(50, 1000)
    r = SimpleNamespace(request_id="int-1", num_prompt_tokens=3, num_computed_tokens=2)
    assert paced_limit([r], speeds, 2048) == 2048
    r.num_computed_tokens = 3
    assert paced_limit([r], speeds, 2048) == 31
    assert paced_limit([r], speeds, 16) == 16
    speeds.ewma_decode_tok_s = 10
    assert paced_limit([r], speeds, 2048) == 2


def test_mixed_gpu_plan():
    jobs = plan("paced")
    assert len(jobs) == 12
    cfg = VLLMRunConfig(num_prompts=18, workload_mode="mixed_lookup", seed=511)
    prompts = _build_prompts(cfg)
    assert prompts == _build_prompts(cfg)
    assert Counter(r["workload_class"] for r in prompts) == {
        "interactive": 6,
        "long_context": 6,
        "reasoning": 6,
    }
    assert all(len(r["gold"]) == 6 and r["gold"].isdigit() for r in prompts)
    assert sum(r["enable_thinking"] for r in prompts) == 6


def test_limit_audit():
    import pytest

    from scripts.paced_report import limits

    step = dict(event="step", token_limit=32, scheduled_tokens=32, num_running=3)
    assert limits([step]) == dict(steps=1, reduced=1, binding=1, median_limit=32, median_running=3)
    with pytest.raises(ValueError):
        limits([dict(step, scheduled_tokens=33)])


def test_grade_answer_after_hidden_tokens_only():
    from scripts.campaign_report import visible_answer

    class Tokenizer:
        def decode(self, ids, skip_special_tokens):
            assert skip_special_tokens
            return "".join(map(str, ids))

    row = SimpleNamespace(metadata={"output_ids": [999999, 100, 123456]}, reasoning_tokens=2)
    assert visible_answer(row, Tokenizer()) == "123456"
    row.reasoning_tokens = 3
    assert visible_answer(row, Tokenizer()) == ""


def test_no_duplicate_or_silent_missing_trials():
    import pytest

    from scripts.paced_report import combine

    job = plan("paced")["parcel-0"]
    part = {
        "runs": {"parcel-0": dict(policy=job["policy"], seed=510, n=96)},
        "changed_sequences": {},
    }
    assert len(combine([part], partial=True)["missing_trials"]) == 11
    with pytest.raises(ValueError):
        combine([part, part], partial=True)
    with pytest.raises(ValueError):
        combine([part])
