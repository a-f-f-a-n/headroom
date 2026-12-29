"""Check pinned Qwen3 chat templates and pilot lengths without model weights."""

import argparse
import json
from pathlib import Path

from headroom.engine.vllm_runner import (
    WORKLOAD_MODES,
    VLLMRunConfig,
    _build_prompts,
    answer_boundary,
)


def validate(tokenizer):
    ids = tokenizer.encode("</think>", add_special_tokens=False)
    if len(ids) != 1 or tokenizer.decode(ids) != "</think>":
        raise ValueError("Unexpected thinking delimiter")
    for thinking in (False, True):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Compute 2+2."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        if ("</think>" in rendered) == thinking:
            raise ValueError("Thinking control ignored")
    for text, expected in [
        ("reason", None),
        ("reason</think>\n\n", None),
        ("reason</think>\n\n4", 2),
    ]:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        marker = tokens.index(ids[0]) + 1 if ids[0] in tokens else len(tokens)
        _, _, stamp, _ = answer_boundary(
            tokens, [(marker, 1), (len(tokens), 2)], tokenizer, True, ids[0]
        )
        if stamp != expected:
            raise ValueError("Answer boundary check failed")
    return ids[0]


def main():
    import transformers

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local", type=Path, help="Optional root of pinned tokenizer snapshots by size"
    )
    args = parser.parse_args()
    report = {}
    for model, revision in json.loads(Path("configs/qwen3_revisions.json").read_text()).items():
        source = args.local / model.split("-")[-1] if args.local else model
        tok = transformers.AutoTokenizer.from_pretrained(source, revision=revision)
        entry = dict(
            revision=revision,
            transformers=transformers.__version__,
            delimiter=validate(tok),
            modes={},
        )
        for mode in WORKLOAD_MODES:
            if mode == "calibration":
                continue
            cfg = VLLMRunConfig(
                model=model,
                revision=revision,
                max_model_len=8192,
                max_tokens_reasoning=3072,
                workload_mode=mode,
                num_prompts=12,
                seed=42,
            )
            items = _build_prompts(cfg)
            lengths = []
            for item in items:
                prompt = tok.apply_chat_template(
                    [dict(role="user", content=item["prompt"])],
                    add_generation_prompt=True,
                    enable_thinking=item["enable_thinking"],
                    tokenize=False,
                )
                lengths.append(
                    len(tok.encode(prompt, add_special_tokens=False)) + item["max_tokens"]
                )
            if len(items) != 12 or max(lengths) > cfg.max_model_len:
                raise ValueError(f"Invalid pilot: {model} {mode}")
            entry["modes"][mode] = dict(
                count=len(items),
                thinking=sum(i["enable_thinking"] for i in items),
                max_context=max(lengths),
            )
        report[model] = entry
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
