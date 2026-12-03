# Reproducibility

This document describes how to reproduce the results of the accompanying
paper, *Residual Drift Detectors under a Common False-Alarm Budget: A
Calibrated Comparison with a Wasserstein Detector*. Table, figure and section
numbers refer to the paper.

## Summary

| Paper results | Workflow |
|---------------|----------|
| Sections 5 and 6, Tables 1 through 7, Figures 2 and 3, Appendices B through F | Main benchmark and diagnostic commands below |
| Section 7, Tables 8 through 10, Figures 4 and 5, Appendix G | 25-site XGBoost run, analysis and figures below |
| Figure 1 | Pipeline diagram; no code involved |

## Synthetic experiments

The synthetic results in Sections 5 and 6 and Appendices B–F were produced by
the workflows in `experiments/`, with the stream counts, search spaces, trial
budgets and seeds fixed in `wasserstein_score/benchmark_protocol.py`. Every
input is generated from those seeds, so no data files are needed. The paper's
runs used 20 CPUs and up to 20 hours per script.

Use `--rescale` for the main, mixture-separation, gradual-drift and batch
benchmarks. The scripts apply the calibration-median rescaling to every
detector. KSWIN uses ranks, and the Wasserstein score is scale-invariant.
The commands for repeated calibration, ablations and sensitivity use raw
squared errors, as in the paper's runs.

```bash
uv run python experiments/run_all_tests.py --rescale
uv run python experiments/severity_sweep.py --rescale
uv run python experiments/ramp_sweep.py --rescale --ramp-lengths 100 250 500 1000 2000 3000 4000
uv run python experiments/calibration_robustness.py
uv run python experiments/ablation_study.py
uv run python experiments/sensitivity_analysis.py
uv run python experiments/batch_checking.py --all --rescale
```

Without `--rescale`, ADWIN and Page-Hinkley read raw squared errors and their
results differ from the paper's. Use runs that include Wasserstein for the
paper's tables: the common false-positive window starts after the largest
warm-up among the detectors in a run, and only with Wasserstein is it the
paper's [3000, 15000).

`severity_sweep.py` writes interactive HTML plots of the quantities in
Figure 3; Figure 2 is drawn from the CSV outputs of `run_all_tests.py`.

## Soil-moisture case

The 25-site study uses the sites in `experiments/soil_sites25.json`. Its hourly
Open-Meteo inputs were retrieved on 5 November 2026 for sites A through D and
30 November 2026 for sites E through Y. See [DATASETS.md](DATASETS.md) for the
variables and file format.

Reproducing the manuscript's values requires these original snapshots. Release
v0.2.0 archives them, together with the outputs of the run reported in the
paper. Download the two assets from the
[v0.2.0 release](https://github.com/FBK-OpenIoT/calibrated-wasserstein-drift/releases/tag/v0.2.0),
check them against the table below, and unzip them at the repository root.
Each archive has a `SHA256SUMS` file for its contents:

```bash
unzip soil_moisture_sites25_inputs_2026-11-30.zip
sha256sum -c SHA256SUMS
```

| 25-site asset | SHA-256 |
| --- | --- |
| `soil_moisture_sites25_inputs_2026-11-30.zip` | `5e072b19d4b3a9607c437e3b38eb7bbe504c19533f27e42af799243f0a79fdf2` |
| `soil_moisture_sites25_outputs_2026-11-30.zip` | `f7fd53db18169c384de580c01d63d2fb3c7c7def6334f199c3b281e2c80062c7` |

The inputs archive fills `data/soil_moisture/sites25/observations`, `control`
and `forecasts`. The outputs archive holds the reported run in
`data/soil_moisture/sites25/forecast_run`, including the Figure 4 and 5
diagnostics. The earlier `soil_moisture_inputs_2026-11-05.zip` asset contains
the four-site inputs only. With the 25-site snapshots in place, run:

```bash
uv run --locked --extra research python -m experiments.soil_moisture --offline \
    --forecaster xgboost --sites-file experiments/soil_sites25.json \
    --data-dir data/soil_moisture/sites25/observations \
    --control-dir data/soil_moisture/sites25/control \
    --forecast-dir data/soil_moisture/sites25/forecasts \
    --output-dir data/soil_moisture/sites25/forecast_run
uv run --locked --extra research python -m experiments.soil_sites_analysis
uv run --locked --extra research --extra figures python -m experiments.plot_soil_sites_overview
uv run --locked --extra research --extra figures python -m experiments.plot_wasserstein_diagnostics
```

The runner writes calibration selections and pooled counts for Tables 8 and 9.
`soil_sites_analysis` writes `analysis_first_summer.csv` for Table 10 and the
Appendix G end-date sensitivity analysis. The primary end date is 30 September
2025. The final two commands generate Figures 4 and 5, respectively. Their
default run directory is `data/soil_moisture/sites25/forecast_run`.

To use fresh inputs, replace `--offline` with `--prepare-only` for an initial
download, then run the offline command. Open-Meteo can revise its archive, so
a fresh download may give different results. The run's `metadata.json` records
input hashes and settings.

### Archived four-site workflow

The `soil_moisture_inputs_2026-11-05.zip` and
`soil_moisture_outputs_2026-11-05.zip` release assets document the earlier
four-site study. Use the runner's default site list with those inputs.
`check_soil_moisture_paper.py` verifies that study's printed values, and
`plot_soil_moisture.py` draws its monitoring figure.

| Four-site asset | SHA-256 |
| --- | --- |
| `soil_moisture_inputs_2026-11-05.zip` | `9ef41110c90acb7342a80eeec62bec9702d212340ac00314aa2cc9a51a6f6d8c` |
| `soil_moisture_outputs_2026-11-05.zip` | `119e4b1e97e3feb587952847388a6be5570b7aba015450817887ee7620646dea` |
