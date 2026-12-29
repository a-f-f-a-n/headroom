# Reproduce the regression study

[Results](regression_results.md) · [Study design](regression_protocol.md) · [Paper review](../research/regression_review.md) · [Public workload checks](transfer_checks.md)

The paid jobs used commit `7f0eee6040e86846a815a84a65c799a5cceda7ae`. The [job ledger](../results/gpu_regression/usage.json) and [raw traces](../results/gpu_regression/artifacts.zip) are checked in. SHA-256 of the ZIP is `709da7a40b5e8f02e3adcc76356ffccb59cb8cb7cb3ab9ccb8c9cbf58fcf043c`. Keep the earlier paced archives for the historical comparisons. Use Python 3.12 at the repository root. These commands allocate no GPU. The two tokenizer commands download pinned tokenizer files on first use. For offline operation, append `--local /path/to/models` to both commands with the pinned tokenizer snapshot inside its `0.6B` subdirectory.

```bash
python -m pip install -e '.[dev]' transformers==5.25.1 jinja2
python -m benchmarks.reports.regression results/gpu_regression --output experiments/regression
python -m benchmarks.quality.parcel_quality --include-regression
python -m benchmarks.analysis.step_fidelity
python -m benchmarks.reports.regression_tables
python -m benchmarks.analysis.matched_regression
python -m benchmarks.analysis.pace_residuals
python -m benchmarks.plots.decoder_view
python -m pytest
ruff check headroom benchmarks tests scripts
```

Build the PDF with Pandoc and XeLaTeX from the docs directory.

```bash
pandoc regression_results.md --pdf-engine=xelatex -o ../research/regression.pdf
```

## How to audit a claim

- [Audit](../experiments/regression/audit.json) records paired differences, 10,000 bootstrap resamples of seeds and all 32 sign patterns. [Runs](../experiments/regression/runs.csv) includes the original seed's new run. The old 89 and 13 are excluded. The order of treatments varies, so join on policy and seed.
- [Requests](../experiments/regression/requests.csv) and [steps](../experiments/regression/steps.csv) join to runs by key. Match requests across treatments by seed and ID. A ready decoder has finished reading the prompt. Each grant after the first output token must account for exactly one more token on these unpreempted streams. No speculative or asynchronous decoding was used.
- [Summary](../experiments/regression/summary.csv) and [concurrency](../experiments/regression/concurrency.csv) count misses in first, pace and end. Hits require all targets and a complete answer. [Identical](../experiments/regression/identical.csv) restricts to unchanged token IDs across all five policies. This post-treatment filter is a sensitivity check.
- [Classes](../experiments/regression/classes.csv) uses client clocks. [Intervals](../experiments/regression/intervals.csv) requires a grant and at least one decoder continuing to the next adjacent scheduler call. The 50 ms threshold is a diagnostic reference for short questions. [Calibration](../experiments/regression/calibration.csv) also includes continuous intervals where every ready decoder was skipped. Its prediction target is elapsed scheduler time, including host effects.
- [Isolated](../experiments/regression/isolated.csv) measures serial service from actual submission, unlike concurrent service measured from intended arrival. The two sessions have different contention and cache histories. [Quality](../experiments/parcel_quality.csv) separates exact answers, an exploratory whitelist and the presence of a unique value. The first two rows are historical.
