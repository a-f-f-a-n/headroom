# Adaptive v3 on a T4

**Keep v3 experimental.** The simulation gain did not reliably transfer to the Qwen3-0.6B T4 experiment. Both policies passed the same 17 of 30 reasoning requests by count. A separate parcel pair exposed a large regression with identical output sequences.

[Protocol](paced_protocol.md) · [Combined report](../experiments/paced.json) · [First archive](../results/gpu_paced/artifacts.zip) · [Continuation](../results/gpu_paced_remaining/artifacts.zip) · [Simulation results](mixed_results.md)

## Five mixed pairs

Each seed used 18 requests, six per class, at 4 arrivals/s and 960 MiB of KV capacity. The comparison uses intended arrivals and natural completion. Compliant answers per second include the time to drain. Quality requires an exact six-digit answer after excluding hidden reasoning and trimming whitespace.

| Seed | v2 passes | v3 passes | v2 compliant/s | v3 compliant/s | Changed sequences |
|---|---:|---:|---:|---:|---:|
| 511 | 17 | 13 | 0.718 | 0.522 | 4 |
| 512 | 15 | 15 | 0.379 | 0.380 | 2 |
| 513 | 15 | 16 | 0.388 | 0.480 | 5 |
| 514 | 16 | 17 | 0.711 | 0.764 | 2 |
| 515 | 13 | 14 | 0.359 | 0.361 | 3 |

V3 was ahead on goodput in four pairs. The loss on seed 511 outweighed the small gains elsewhere. Mean v3 minus v2 was −0.00975/s, 95% paired bootstrap [−0.10670, +0.06558], two-sided sign-flip p = 1.00. The corresponding exact-answer difference was +0.00662/s [−0.01231, +0.03332]. The small sample cannot establish equivalence.

| Class | Timing v2 | Timing v3 | Exact and timely v2 | Exact and timely v3 |
|---|---:|---:|---:|---:|
| Short | 30/30 | 30/30 | 30 | 30 |
| Long | 29/30 | 28/30 | 10 | 10 |
| Reasoning | 17/30 | 17/30 | 3 | 4 |

All 90 first tokens arrived on time for each policy. For both policies 26 reasoning answers completed, eight missed only the visible-answer deadline, one completed answer missed both visible-answer and total deadlines, and four stopped at their token limit. No preemptions occurred. Mean per-run P95 TTFT rose from 210 to 272 ms and P95 TPOT from 26.8 to 39.6 ms. Outputs differed on 16 of 90 inputs. Timing differences include changes in generated work. V3 reached its reduced limit on 102 of 9,657 logged scheduler steps, including warmup.

## Matched parcel pair

At 6 arrivals/s on seed 510, all 96 generated sequences matched exactly. Both started and completed all 96 within first-token and end-to-end targets. V2 passed 89 combined deadlines and v3 passed 13. Neither had a strict exact-format answer. V3 reached its reduced limit on 326 of 492 scheduler steps. Active requests at the median step increased from three to ten. Neither run preempted requests. An aggregate cap can delay decodes when native batch order gives slots to continuing prefill. The trace lacks request-level scheduled counts to verify this explanation. The two interventions changed together and v2 ran first.

![Active requests and token timing against target](../experiments/parcel_probe.png)

Using the same lengths and arrivals, [replay](../experiments/parcel_probe.csv) predicted 16 vs 84 passes at original costs and 94 vs 96 after rescaling prefill. Both rankings reversed on hardware. This is a single diagnostic pair. Avoid generalizing the magnitude.

## Audit and reproduction

The first checkpoint command timed out. Recovery preserved six trials including both parcel runs and both pairs for 511–512. The next allocation ran only 513–515. Both archives verified against their own hashes and source commits. The continuation changed campaign selection and checkpoint timeout. Run `git diff 7675ddd b0459e3 -- headroom benchmarks/pilot.py` to check that the runtime code stayed unchanged. The CLI reported zero assignments after shutdown. Session durations at 1.32 CU/hour imply approximately 0.59 CU in total. This estimate is separate from the observed balance change of 0.45 CU.

With Transformers 5.25.1, Jinja2 and the development environment installed, run the following from the repository root. The first two commands use the pinned tokenizer. Supply `--local /path/to/snapshots` with a `0.6B` subdirectory for offline use. No GPU allocation is needed.

```bash
python -m benchmarks.campaign_preflight --campaign paced
python -m scripts.paced_report results/gpu_paced --resume results/gpu_paced_remaining
python -m benchmarks.quality.parcel_probe
python -m benchmarks.plots.plot_replication
(cd research && pandoc headroom.md --pdf-engine=xelatex -o headroom.pdf)
```

For a new paid run follow [the campaign instructions](campaign.md) with campaign `paced`. The continuation is specific to the two archived sessions.
