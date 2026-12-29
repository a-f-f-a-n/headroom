"""Single-queue traversal experiment on parcel inputs. Keep the original simulator default."""

import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks.analysis.deadlines import read
from benchmarks.analysis.replay_sim_fidelity import _records_to_specs
from benchmarks.reports.regression import FIRST, V3
from benchmarks.simulation.mixed import metrics
from benchmarks.simulation.sweep import write
from headroom.engine.service import ServiceTargets
from headroom.engine.vllm_scheduler import (
    HeadroomVLLMConfig,
    OnlineEngineTelemetry,
    victim_eviction_score,
)
from headroom.schedulers.base import BatchPlan
from headroom.schedulers.experimental import AdaptiveV3
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator


def allocate(plan, order, budget):
    """Spend a single total budget in running order, then serve new admissions."""
    out = BatchPlan()
    for key in [*order, *plan.admit_ids]:
        if budget <= 0:
            break
        if key in plan.decode_ids:
            out.decode_ids.append(key)
            budget -= 1
        elif key in plan.prefill_chunks:
            n = min(plan.prefill_chunks[key], budget)
            out.prefill_chunks[key] = n
            budget -= n
            if key in plan.admit_ids:
                out.admit_ids.append(key)
    return out


class OrderedReplay(AdaptiveV3):
    """Same simulator costs, admission and progress accounting. Different traversal."""

    def __init__(self, decode_first):
        super().__init__(protect_decode=False)
        self.decode_first = decode_first
        self.cfg = HeadroomVLLMConfig(policy=FIRST if decode_first else V3)
        self.online = OnlineEngineTelemetry()
        self.omitted = 0

    def on_request_complete(self, req, output_tokens):
        self.online.targets[req.request_id] = ServiceTargets.from_view(req)
        self.online.observe_completion(req.request_id, output_tokens)
        self.online.targets.pop(req.request_id)
        super().on_request_complete(req, output_tokens)

    def on_step_complete(self, dt_s, num_prefill_tokens, num_decode_tokens, num_preemptions=0):
        self.online.observe_step(dt_s, num_prefill_tokens, num_decode_tokens, num_preemptions)
        super().on_step_complete(dt_s, num_prefill_tokens, num_decode_tokens, num_preemptions)

    def build_batch(self, state):
        plan = super().build_batch(state)
        if not plan.decode_ids or not plan.prefill_chunks:
            return plan

        def score(r):
            self.online.targets[r.request_id] = ServiceTargets.from_view(r)
            computed = r.prefilled_tokens + max(0, r.generated_tokens - 1)
            info = dict(
                request_id=r.request_id,
                arrival_time=r.arrival_time_s,
                prompt_tokens=r.prompt_tokens,
                cached_tokens=r.cached_prefix_tokens,
                num_output_tokens=r.generated_tokens,
                num_computed_tokens=computed,
                num_preemptions=r.num_preemptions,
                kv_blocks=max(
                    1, (computed + state.block_size_tokens - 1) // state.block_size_tokens
                ),
                in_reasoning=r.in_reasoning_phase,
            )
            return (
                self.decode_first and r.remaining_prompt_tokens > 0,
                victim_eviction_score(info, state.now_s, self.cfg, self.online),
            )

        order = [r.request_id for r in sorted(state.running, key=score)]
        target = min(r.tpot_slo_s for r in state.running if r.request_id in plan.decode_ids)
        budget = len(plan.decode_ids) + max(
            1, int((target - 1 / self.ewma_decode_tok_s) * self.ewma_prefill_tok_s)
        )
        out = allocate(plan, order, min(state.max_num_batched_tokens, budget))
        self.omitted += len(plan.decode_ids) - len(out.decode_ids)
        return out


def probe():
    root = Path("results/gpu_paced")
    with ZipFile(root / "artifacts.zip") as z:
        for key, p, rows in read(root, "parcel"):
            if p["policy"] != V3:
                continue
            with z.open(key + "/trace.jsonl") as f:
                init = next(x for x in map(json.loads, f) if x["event"] == "init")
            for scale in (1, 0.65):
                cfg = SimulatorConfig(
                    **json.loads(Path("configs/sim_t4_qwen3_0_6b_roofline.json").read_text())
                )
                cfg.total_kv_blocks = init["total_blocks"]
                cfg.block_size_tokens = init["block_size"]
                cfg.prefill_ms_per_token *= scale
                for first in (False, True):
                    policy = OrderedReplay(first)
                    result = DiscreteEventSimulator(cfg).run(_records_to_specs(rows), policy)
                    if len(result.records) != len(rows):
                        raise ValueError("Dropped requests")
                    yield dict(
                        scale=scale,
                        decode_first=first,
                        omitted=policy.omitted,
                        **metrics(result.records, result.total_time_s),
                    )


if __name__ == "__main__":
    write(Path("experiments/order_probe.csv"), list(probe()))
