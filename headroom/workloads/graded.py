"""Seeded retrieval with exact answers and mixed prompt lengths."""

import random


def graded(cfg):
    held_out = cfg.workload_mode == "graded_holdout"
    rng = random.Random(cfg.seed)
    rows = []
    for i in range(cfg.num_prompts):
        long = rng.random() < 0.5
        n = rng.randint(48, 75) if long else 2
        target = rng.randrange(n)
        values = [str(rng.randrange(100000, 1000000)) for _ in range(n)]
        if held_out:
            lines = [f"Parcel {j} has tag {v}." for j, v in enumerate(values)]
            task = f"What is the tag of parcel {target}? Return only the six digits."
        else:
            lines = [f"Station {j}: reading {v}" for j, v in enumerate(values)]
            task = f"Output just the six-digit reading for station {target}."
        rows.append(
            dict(
                request_id=f"{'lng' if long else 'int'}-{i:04d}",
                arrival_time_s=round((i + rng.random() * 0.5) / cfg.arrival_rate_rps, 6),
                workload_class="long_context" if long else "interactive",
                prompt="\n".join([*lines, task]),
                gold=values[target],
                enable_thinking=False,
                max_tokens=cfg.max_tokens_long_context if long else cfg.max_tokens_interactive,
                ignore_eos=cfg.fixed_output_length,
                prefix_group_id=None,
            )
        )
    return rows


def mixed_lookup(cfg):
    """Equal counts of direct lookup, long table lookup and two-step arithmetic."""
    if cfg.num_prompts % 3:
        raise ValueError("Require complete class triples")
    rng = random.Random(cfg.seed)
    ids = ["int", "lng", "rea"] * (cfg.num_prompts // 3)
    rng.shuffle(ids)
    rows = []
    for i, kind in enumerate(ids):
        thinking = kind == "rea"
        if thinking:
            start = rng.randint(110000, 880000)
            n, size = rng.randint(3, 9), rng.randint(11, 99)
            text = f"A store has {start} items and receives {n} boxes of {size} items each. How many items now?"
            gold = start + n * size
        else:
            count = 64 if kind == "lng" else 2
            target = rng.randrange(count)
            tags = rng.sample(range(100000, 1000000), count)
            text = "\n".join(f"Box {j} has tag {tag}." for j, tag in enumerate(tags))
            text += f"\nWhat is the tag of box {target}?"
            gold = tags[target]
        rows.append(
            dict(
                request_id=f"{kind}-{i:04d}",
                arrival_time_s=round((i + rng.random() * 0.5) / cfg.arrival_rate_rps, 6),
                workload_class={"int": "interactive", "lng": "long_context", "rea": "reasoning"}[
                    kind
                ],
                prompt=text + " Return only the six digits without punctuation.",
                gold=str(gold),
                enable_thinking=thinking and cfg.enable_thinking,
                max_tokens=cfg.max_tokens_reasoning if thinking else cfg.max_tokens_interactive,
                ignore_eos=cfg.fixed_output_length,
                prefix_group_id=None,
            )
        )
    return rows
