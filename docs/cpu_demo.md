# CPU demonstration

From the checkout root with Python 3.12 on Linux, use a fresh output directory for each run.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -c requirements-dev.txt -e '.[dev]'
ruff check headroom benchmarks tests scripts
pytest
headroom simulate --output results/tmp/example --workload memory_constrained --requests 32 --rate 4
headroom visualize results/tmp/example/* --output results/tmp/trace.html
```

Open the local HTML file in a browser. Filter by request ID, expand a row and compare waits, preemptions and deadlines. The demo uses an illustrative constrained configuration. For the calibrated study, run the commands below from the root. They regenerate the corresponding experiment tables and plot.

```bash
headroom audit > results/tmp/audit.csv
headroom sweep
headroom report
OPENBLAS_NUM_THREADS=1 python -m benchmarks.simulation.ablate
python -m benchmarks.analysis.replay_sim_fidelity --matrix-dir results/gpu_m10 --sim-cfg-06b configs/sim_t4_qwen3_0_6b_roofline.json --out experiments/fidelity.json
```

To reproduce the [mixed results](mixed_results.md), follow the CPU commands there. Use [the T4 report](paced_results.md) for offline hardware analysis. To explore the replication by class, download `experiments/explorer.html` and open it locally.
