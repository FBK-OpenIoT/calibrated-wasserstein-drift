# Changelog

All notable changes to this project will be documented in this file. The format
is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-03

This release includes the 25-site XGBoost soil-moisture workflow and the scripts for the season-matched analysis and figures. Its release assets archive the 25-site input snapshots and the outputs of the reported run. The earlier four-site study is available in release v0.1.0.

### Added

- Gradual-drift (linear ramp) scenarios: `ramp_length` in
  `abrupt_linear_drift_stream` and `friedman_f1_f2_switch` (default 0, the
  unchanged abrupt switch), and `experiments/ramp_sweep.py`, which calibrates
  the detectors once per family on the abrupt scenario and evaluates ramps of
  100, 250, 500 and 1000 samples with a horizon of the ramp length plus 1000.
- CD-MOA change-detection metrics (Bifet et al., 2013): `mtfa` (mean time
  between false alarms, on the held-out drift-free streams), `mtd`, `mdr`,
  `mtr`, plus `mtfa_lower_bound` and `mtr_lower_bound` from the Poisson upper
  bound, which stay finite when no false alarm is observed. Every test-results
  row of `evaluate_with_params` and `evaluate_fixed_detector` now has them;
  `add_cd_moa_metrics` and `experiments/cd_moa_table.py` compute them for
  saved runs without rerunning the benchmark.
