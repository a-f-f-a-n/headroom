"""CPU-only check of the exact campaign prompts against pinned chat templates."""

import argparse
import json
from pathlib import Path

from benchmarks.campaign import plan
from benchmarks.quality.tokenizer_check import validate
from headroom.engine.vllm_runner import VLLMRunConfig, _build_prompts


def check_kv_context(size, context, kv_mib):
    """Single-GPU FP16 KV lower bound for the three pinned dense Qwen3 revisions."""
    if not kv_mib:
        return
    layers = {"0.6B": 28, "1.7B": 28, "4B": 36}[size]
    # K and V, eight heads of width 128, two bytes per element.
    minimum = context * layers * 2 * 8 * 128 * 2
    if minimum > kv_mib * 2**20:
        raise ValueError(
            f"{size} context {context} requires at least {minimum / 2**20:g} MiB KV, configured {kv_mib} MiB"
        )


def preflight(local, extra=False, campaign=None):
    from transformers import AutoTokenizer

    revisions = json.loads(Path("configs/qwen3_revisions.json").read_text())
    cache = {}
    groups = (
        ("followup", "boundary")
        if extra
        else ("controls", "primary", "invariance", "generalization")
    )
    for group in (campaign,) if campaign else groups:
        for key, p in plan(group).items():
            size = p.get("model", "0.6B")
            model = "Qwen/Qwen3-" + size
            cfg = VLLMRunConfig(
                model=model,
                revision=revisions[model],
                max_model_len=p.get("context", 8192),
                seed=p["seed"],
                num_prompts=p.get("requests", 12),
                arrival_rate_rps=p.get("rate", 1.5),
                workload_mode=p.get("workload", "heterogeneous"),
                fixed_output_length=p.get("fixed", False),
                max_tokens_interactive=p.get("interactive", 96),
                max_tokens_reasoning=p.get("reasoning", 3072),
            )
            check_kv_context(size, cfg.max_model_len, p.get("kv_mib"))
            if size not in cache:
                cache[size] = AutoTokenizer.from_pretrained(
                    local / size if local else model, revision=cfg.revision
                )
                validate(cache[size])
            tok = cache[size]
            rows = _build_prompts(cfg)
            lengths = []
            for r in rows:
                text = tok.apply_chat_template(
                    [dict(role="user", content=r["prompt"])],
                    add_generation_prompt=True,
                    enable_thinking=r["enable_thinking"],
                    tokenize=False,
                )
                lengths.append(len(tok.encode(text, add_special_tokens=False)) + r["max_tokens"])
            if len(rows) != cfg.num_prompts or max(lengths) > cfg.max_model_len:
                raise ValueError(key)
            yield dict(group=group, key=key, model=model, count=len(rows), max_context=max(lengths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--campaign")
    args = parser.parse_args()
    print(json.dumps(list(preflight(args.local, args.extra, args.campaign)), indent=2))
