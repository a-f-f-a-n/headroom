# Inference monitor

## Try the demo

From the repository root run `python demo.py` with Python 3.11 or newer. Visit [localhost:8765](http://127.0.0.1:8765). The server uses the standard library, binds to loopback by default and serves bundled assets. No GPU, account, npm or external requests are required. Use `--port 8766` if the default port is occupied.

1. **Monitor** opens partway through a recorded NVIDIA T4 run. Press play or click the throughput chart to seek. Select a mixed decision to inspect how many tokens went to reading prompts and how many went to active decodes.
2. **Scheduler comparison** switches the replay between policies. The seven parcel policies saw the same 96 requests on seed 1501. The table summarizes [five seeds](ladder_gpu.md), so the counters during a replay need not equal the table. The scheduler menu also includes **Mixed reasoning**, which replays async v4, synchronous v4 and stock vLLM on the same 18 arrivals.
3. **Benchmarks** covers a separate test against native async vLLM. Change the metric, inspect a load level, then switch between transfer workloads. The load table defaults to the [guarded rerun](capacity_results.md#three-seeds-with-the-admission-guard). Select **original** to see the earlier single-seed window. The chart above the table always shows the short sweep. See the [protocol](capacity_protocol.md) for thresholds and timing definitions.

## Follow a live pilot

Use two terminals on the same Linux GPU machine and the same checkout. Install into a fresh Python 3.12 environment with `python -m pip install -e '.[gpu]'`. The pilot downloads the pinned public model and consumes GPU time. The monitor never allocates a GPU.

Start the monitor first. Choose a fresh directory for each pilot.

```bash
python demo.py --live results/tmp/local-pilot
```

Run the pilot in the second terminal.

```bash
python -m benchmarks.pilot --policy guarded_v4_table --async-scheduling \
  --workload graded_holdout --seed 1701 --requests 96 --interactive 256 \
  --kv-mib 960 --rate 6 --output results/tmp/local-pilot
```

Select **Local GPU session** to return from a replay. The page polls every 400 ms. Waiting means no client samples have arrived. Stale means there was no sample for at least two seconds. Finished requires a summary file and the expected request count. Older pilots missing the final sample show Partial. The last scheduler step reflects the last batch decision, which can precede final completion.

- `live.jsonl` reports cumulative tokens delivered to the client, completed requests, timing passes and the most recent GPU sample at roughly 250 ms intervals. The plot estimates tokens/s from counter changes over the preceding second.
- `trace.jsonl` reports engine steps, including running and queued counts, KV usage, grants and ready decoders. These internal measurements require a Headroom scheduler. Stock trials leave them unavailable.
- The API serves numeric telemetry, model and policy metadata. It does not serve arbitrary files, prompts, or generated output. Keep the server local. Use SSH port forwarding for a remote GPU host.
- Deadline attainment counts completed records meeting the timing and completion checks. During playback it excludes requests still in progress. The report scores all offered requests and breaks out answer accuracy. Fixed-output probes have their own timing-only score.

## Rebuild the offline version

With the package installed and the archived runs present, run `python -m scripts.build_dashboard Headroom.html`. This regenerates the bundled data and a standalone HTML file. Use `python -m scripts.build_dashboard docs/headroom-demo.zip` to update the portable download after changing assets or data. Open the extracted HTML file in a browser for the interactive demo without a server. The exporter checks SHA-256 digests, aligns client and scheduler clocks using admissions and checks emitted token counts. It embeds the Inter font and its license.
