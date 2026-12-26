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
