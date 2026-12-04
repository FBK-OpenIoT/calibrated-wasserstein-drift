# Reproducibility

This document describes how to reproduce the results of the accompanying
paper, *Residual Drift Detectors under a Common False-Alarm Budget: A
Calibrated Comparison with a Wasserstein Detector*. Table, figure and section
numbers refer to the paper.

## Summary

| Paper results | Script |
|---------------|--------|
| Table 1, Appendices B and C | `run_all_tests.py --rescale` |
| Table 2 (CD-MOA metrics) | `cd_moa_table.py`, on the output of `run_all_tests.py --rescale` |
| Table 3 (mixture separation) | `severity_sweep.py --rescale` |
| Table 4 (gradual drift) | `ramp_sweep.py --rescale` |
| Table 5 (repeated calibration) | `calibration_robustness.py` |
| Table 6, Appendix F (batches) | `batch_checking.py --all --rescale` |
| Table 7 (repeated calibration in batches) | `calibration_robustness.py --batch-size B` |
| Appendix D (ablations) | `ablation_study.py` |
| Appendix E (sensitivity) | `sensitivity_analysis.py` |
| Figures 2 and 3 | Values from `run_all_tests.py` and `severity_sweep.py`; see below |
| Tables 8 through 10, Figures 4 and 5, Appendix G | 25-site soil-moisture run, analysis and figures |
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
squared errors, as in the paper's runs. Install the `research` extra first:

```bash
uv sync --locked --extra research
uv run python experiments/run_all_tests.py --rescale
uv run python experiments/severity_sweep.py --rescale
uv run python experiments/ramp_sweep.py --rescale --ramp-lengths 100 250 500 1000 2000 3000 4000
uv run python experiments/calibration_robustness.py
uv run python experiments/ablation_study.py
uv run python experiments/sensitivity_analysis.py
uv run python experiments/batch_checking.py --all --rescale
uv run python experiments/cd_moa_table.py --input data/median_rescaled/test_summary_results.csv
```

`ramp_sweep.py` also evaluates the abrupt scenario, so its output contains
every row of Table 4, including the abrupt rows (ramp length 0). The paired
counts behind the text's McNemar comparison of ramp detections come from
`ramp_sweep_per_stream.csv`.

`cd_moa_table.py` gives the CD-MOA metrics of Table 2. MTD and MTR are n/a (NaN)
where the conditional-delay reporting criterion of Table 1 fails
(`conditional_delay_reportable`). The capped delay, flicker and the Wilson
interval of MDR in Table 2 come from `test_summary_results.csv` of the same run.
The Friedman mean ranks and Nemenyi comparisons of Appendix C are printed in the
run's Markdown report rather than saved as a CSV; the Wilcoxon and McNemar
results are saved as `significance_*.csv`.

Table 7 repeats the Wasserstein calibration on bimodal shift with 20
calibration draws at each batch size. One run per batch size, each in its own
output directory:

```bash
for B in 1 10 50 100; do
  uv run python experiments/calibration_robustness.py --scenarios "Bimodal shift" \
      --batch-size $B --seeds $(seq 42 61) --output-dir data/batch_robustness/batch_$B
done
```

Each calibration draw is set by the position of its seed in `--seeds`, not by
the seed's value, and under the largest-admissible window rule the Optuna seed
does not affect the Wasserstein selection. Any 20 distinct seeds therefore
reproduce the table, and the first five draws at batch size 1 are those of
Table 5. Use a fresh output directory, or the same seed list with `--resume`.

Without `--rescale`, ADWIN and Page-Hinkley read raw squared errors and their
results differ from the paper's. Use runs that include Wasserstein for the
paper's tables: the common false-positive window starts after the largest
warm-up among the detectors in a run, and only with Wasserstein is it the
paper's [3000, 15000).

The repository does not include the script that drew Figures 2 and 3. Their
values come from `test_summary_results.csv` of the main run (Figure 2) and
`severity_sweep_results.csv` (Figure 3), and `severity_sweep.py` also writes
interactive HTML plots of the Figure 3 quantities.

## Soil-moisture case

The 25-site study uses the sites in `experiments/soil_sites25.json`. Its hourly
Open-Meteo inputs were retrieved on 5 November 2026 for sites A through D and
30 November 2026 for sites E through Y. See [DATASETS.md](DATASETS.md) for the
variables and file format.

Reproducing the manuscript's values requires these original snapshots. Release
v0.2.0 archives them, together with the outputs of the run reported in the
paper. Download the two assets from the
[v0.2.0 release](https://github.com/FBK-OpenIoT/calibrated-wasserstein-drift/releases/tag/v0.2.0)
and check them against this table:

| 25-site asset | SHA-256 |
| --- | --- |
| `soil_moisture_sites25_inputs_2026-11-30.zip` | `5e072b19d4b3a9607c437e3b38eb7bbe504c19533f27e42af799243f0a79fdf2` |
| `soil_moisture_sites25_outputs_2026-11-30.zip` | `f7fd53db18169c384de580c01d63d2fb3c7c7def6334f199c3b281e2c80062c7` |

Unzip the inputs at the repository root. They fill
`data/soil_moisture/sites25/observations`, `control` and `forecasts`, and the
archive's `SHA256SUMS` file checks every extracted file:

```bash
sha256sum soil_moisture_sites25_*.zip
unzip soil_moisture_sites25_inputs_2026-11-30.zip
sha256sum -c SHA256SUMS && rm SHA256SUMS
```

The outputs archive holds the reported run in
`data/soil_moisture/sites25/forecast_run`, including the Figure 4 and 5
diagnostics. The commands below write to that same directory, so unzip the
archived outputs elsewhere to compare them with a rerun, for example with
`unzip soil_moisture_sites25_outputs_2026-11-30.zip -d archived`. With the
inputs in place, run:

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

The runner writes the calibration selections (`ifs_selection.csv`,
`era5_land_selection.csv`) for Table 8 and the pooled counts (`summary.csv`)
for Table 9. `soil_sites_analysis` writes `analysis_first_summer.csv` for
Table 10 and the Appendix G end-date sensitivity analysis; the primary end date
is 30 September 2025. The other Appendix G results come from the runner's
`target_gap_summary.csv`, `episode_definition_sensitivity.csv` and
`alarm_matching_sensitivity.csv`, from `analysis_minima.csv` and
`analysis_upgrade_detection.csv` of `soil_sites_analysis`, and from
`experiments/soil_sites25_info.json`. The final two commands generate Figures 4 and 5, respectively. Their
default run directory is `data/soil_moisture/sites25/forecast_run`.

To use fresh inputs, replace `--offline` with `--prepare-only` for an initial
download, then run the offline command. Open-Meteo can revise its archive, so
a fresh download may give different results. The run's `metadata.json` records
input hashes and settings.

### Archived four-site workflow

The `soil_moisture_inputs_2026-11-05.zip` and
`soil_moisture_outputs_2026-11-05.zip` assets of
[release v0.1.0](https://github.com/FBK-OpenIoT/calibrated-wasserstein-drift/releases/tag/v0.1.0)
document the earlier four-site study. The inputs archive fills `data/tests`
(observations), `data/soil_moisture/control` and `data/soil_moisture/forecasts`,
which are the runner's defaults, as is its four-site list.
`check_soil_moisture_paper.py` verifies that study's printed values, and
`plot_soil_moisture.py` draws its monitoring figure. The table and section
numbers in the checker refer to the four-site manuscript, not to the paper
described above:

```bash
unzip soil_moisture_inputs_2026-11-05.zip
sha256sum -c SHA256SUMS && rm SHA256SUMS
uv run --locked --extra research python -m experiments.soil_moisture --offline
uv run --locked --extra research python -m experiments.check_soil_moisture_paper \
    --run-dir data/soil_moisture/forecast_run
uv run --locked --extra research --extra figures python -m experiments.plot_soil_moisture
```

| Four-site asset | SHA-256 |
| --- | --- |
| `soil_moisture_inputs_2026-11-05.zip` | `9ef41110c90acb7342a80eeec62bec9702d212340ac00314aa2cc9a51a6f6d8c` |
| `soil_moisture_outputs_2026-11-05.zip` | `119e4b1e97e3feb587952847388a6be5570b7aba015450817887ee7620646dea` |
