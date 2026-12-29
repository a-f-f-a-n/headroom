"""Build an offline inspection of decoder service from checksum-verified native traces."""

import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks.analysis.deadlines import read
from benchmarks.reports.regression import FIRST, V2, V3
from headroom.engine.vllm_runner import _normalize_vllm_req_id as normalize
from headroom.metrics.collector import is_slo_met

NAMES = {
    V2: "V2",
    "elastic_reserve": "Reserve only",
    "paced_only": "Cap only",
    V3: "V3",
    FIRST: "Decoders first",
}


def data(root):
    results = {}
    with ZipFile(root / "artifacts.zip") as z:
        for key, job, rows in read(root, "factor510-"):
            if any(r.num_preemptions for r in rows):
                raise ValueError("Only supports non-preempted streams")
            series = {r.request_id: [] for r in rows}
            with z.open(key + "/trace.jsonl") as f:
                for e in map(json.loads, f):
                    if e["event"] != "step":
                        continue
                    grants = {normalize(k): v for k, v in e["allocations"].items()}
                    for k in map(normalize, e["ready_decodes"]):
                        if k in series:
                            series[k].append(
                                [
                                    e["step"],
                                    int(k in grants),
                                    e["scheduled_tokens"],
                                    e["token_limit"],
                                ]
                            )
            for r in rows:
                ticks = series[r.request_id]
                if sum(s[1] for s in ticks) != r.output_tokens - 1:
                    raise ValueError("Decoder grant mismatch")
                entry = results.setdefault(
                    r.request_id,
                    dict(
                        prompt=r.prompt_tokens,
                        target=round(1000 * r.tpot_slo_s),
                        ids=r.metadata["output_ids"],
                        runs={},
                    ),
                )
                if entry["ids"] != r.metadata["output_ids"]:
                    raise ValueError("Outputs must match for this probe")
                entry["runs"][NAMES[job["policy"]]] = dict(
                    ticks=ticks,
                    passAll=is_slo_met(r),
                    pace=round(r.tpot_s * 1000, 1),
                    first=round(r.ttft_s * 1000),
                )
    if len(results) != 96 or any(len(v["runs"]) != 5 for v in results.values()):
        raise ValueError("Incomplete 510 comparison")
    return {
        k: dict(
            prompt=v["prompt"],
            target=v["target"],
            n=len(v["ids"]),
            runs={name: v["runs"][name] for name in NAMES.values()},
        )
        for k, v in sorted(results.items(), key=lambda pair: pair[0][-4:])
    }


def render(root):
    template = Path(__file__).with_suffix(".html").read_text()
    return template.replace(
        "__RUNS__", json.dumps(data(root), separators=(",", ":")).replace("<", "\\u003c")
    )


if __name__ == "__main__":
    Path("experiments/decoder_view.html").write_text(render(Path("results/gpu_regression")))
