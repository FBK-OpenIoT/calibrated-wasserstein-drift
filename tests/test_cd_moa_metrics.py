import numpy as np
import pandas as pd
import pytest

from wasserstein_score.evaluation import (
    CD_MOA_METRICS,
    _poisson_rate_upper_bound,
    add_cd_moa_metrics,
    cd_moa_metrics,
    evaluate_fixed_detector,
    evaluate_with_params,
)


def test_cd_moa_metrics_follow_their_definitions():
    m = cd_moa_metrics(
        false_alarms=4,
        exposure_samples=40_000,
        detection_rate=0.8,
        mean_delay=50.0,
        false_alarm_ucb_per_1000=0.2,
    )
    assert m["mtfa"] == 10_000
    assert m["mtfa_lower_bound"] == pytest.approx(5_000)
    assert m["mtd"] == 50.0
    assert m["mdr"] == pytest.approx(0.2)
    assert m["mtr"] == pytest.approx(10_000 / 50 * 0.8)
    assert m["mtr_lower_bound"] == pytest.approx(5_000 / 50 * 0.8)


def test_cd_moa_mtfa_is_infinite_without_false_alarms_but_its_bound_is_finite():
    ucb = _poisson_rate_upper_bound(0, 30_000)
    m = cd_moa_metrics(
        false_alarms=0,
        exposure_samples=30_000,
        detection_rate=1.0,
        mean_delay=10.0,
        false_alarm_ucb_per_1000=ucb,
    )
    assert np.isinf(m["mtfa"]) and np.isinf(m["mtr"])
    assert m["mtfa_lower_bound"] == pytest.approx(1000 / ucb)
    assert np.isfinite(m["mtr_lower_bound"])


def test_cd_moa_mtr_is_zero_when_nothing_is_detected():
    m = cd_moa_metrics(
        false_alarms=2, exposure_samples=1_000, detection_rate=0.0, mean_delay=np.nan
    )
    assert m["mdr"] == 1.0
    assert np.isnan(m["mtd"])
    assert m["mtr"] == 0.0


def test_cd_moa_mtr_is_infinite_for_zero_delay():
    m = cd_moa_metrics(
        false_alarms=1, exposure_samples=1_000, detection_rate=1.0, mean_delay=0.0
    )
    assert np.isinf(m["mtr"])


def test_cd_moa_mtfa_is_undefined_without_drift_free_exposure():
    m = cd_moa_metrics(
        false_alarms=0, exposure_samples=0, detection_rate=0.5, mean_delay=10.0
    )
    assert np.isnan(m["mtfa"]) and np.isnan(m["mtr"])
    assert m["mdr"] == 0.5 and m["mtd"] == 10.0


def test_add_cd_moa_metrics_works_on_saved_results_and_requires_inputs():
    saved = pd.DataFrame({
        "algorithm": ["a", "b"],
        "null_n_false_alarms": [2, 0],
        "null_active_samples": [20_000, 20_000],
        "null_poisson_ucb_per_1000": [0.3, 0.15],
        "detection_rate": [0.5, 1.0],
        "mean_first_delay_raw": [100.0, 25.0],
    })
    out = add_cd_moa_metrics(saved)
    assert list(out["mtfa"]) == [10_000, np.inf]
    assert out.loc[0, "mtr"] == pytest.approx(10_000 / 100 * 0.5)
    assert set(CD_MOA_METRICS) <= set(out.columns)
    assert "mtfa" not in saved.columns  # input left unchanged

    with pytest.raises(ValueError, match="missing columns"):
        add_cd_moa_metrics(saved.drop(columns="null_active_samples"))


def test_evaluate_with_params_reports_cd_moa_metrics_from_null_streams():
    rng = np.random.default_rng(0)
    drifted = [
        np.concatenate([rng.normal(0, 1, 100), rng.normal(0, 30, 60)])
        for _ in range(3)
    ]
    null = [rng.normal(0, 1, 160) for _ in range(4)]
    test_df, _ = evaluate_with_params(
        test_streams={"example": drifted},
        best_params={"ph": {"threshold": 50.0, "delta": 0.005}},
        drift_at=100,
        algorithms=["ph"],
        n_bootstrap=10,
        verbose=False,
        detection_horizon=40,
        null_streams=null,
    )
    row = test_df.iloc[0]
    assert row["mdr"] == pytest.approx(1 - row["detection_rate"])
    expected = cd_moa_metrics(
        false_alarms=row["null_n_false_alarms"],
        exposure_samples=row["null_active_samples"],
        detection_rate=row["detection_rate"],
        mean_delay=row["mean_first_delay_raw"],
        false_alarm_ucb_per_1000=row["null_poisson_ucb_per_1000"],
    )
    if not row["conditional_delay_reportable"] and row["detection_rate"] > 0:
        expected.update(mtd=np.nan, mtr=np.nan, mtr_lower_bound=np.nan)
    for name in CD_MOA_METRICS:
        assert row[name] == pytest.approx(expected[name], nan_ok=True)


def test_cd_moa_table_script_keeps_identifiers_and_metrics(tmp_path):
    from experiments.cd_moa_table import main

    saved = pd.DataFrame({
        "dataset": ["linear"],
        "scenario": ["abrupt"],
        "algorithm": ["ph"],
        "null_n_false_alarms": [1],
        "null_active_samples": [5_000],
        "null_poisson_ucb_per_1000": [0.9],
        "detection_rate": [1.0],
        "mean_first_delay_raw": [50.0],
        "unrelated": ["dropped"],
    })
    source = tmp_path / "test_summary_results.csv"
    saved.to_csv(source, index=False)
    main(["--input", str(source)])

    table = pd.read_csv(tmp_path / "cd_moa_metrics.csv")
    assert list(table.columns) == [
        "dataset", "scenario", "algorithm", "detection_rate", *CD_MOA_METRICS
    ]
    assert table.loc[0, "mtr"] == pytest.approx(5_000 / 50)


class _ScriptedAlarms:
    """Raises an alarm at the indices encoded as large values in the stream."""

    window_size = 2

    def __init__(self):
        self.drift_detected = False

    def update(self, x):
        self.drift_detected = x > 100


def _alarms_at(indices, length=40):
    stream = np.zeros(length)
    stream[list(indices)] = 1000.0
    return stream


def test_fixed_detector_evaluation_reports_cd_moa_metrics():
    (row,) = evaluate_fixed_detector(
        _ScriptedAlarms,
        calibration_streams=[_alarms_at([])],
        test_streams={"example": [_alarms_at([21]), _alarms_at([23])]},
        drift_at=20,
        null_streams=[_alarms_at([30]), _alarms_at([])],
        detection_horizon=5,
        n_jobs=1,
    )
    # One null alarm over the post-warm-up samples of two null streams.
    assert row["mtfa"] == pytest.approx(row["null_active_samples"] / 1)
    assert row["mean_first_delay_raw"] == pytest.approx(2.0)  # delays 1 and 3
    assert row["mdr"] == 0.0
    # Two detected streams are below the reporting minimum, so MTD and MTR are withheld.
    assert not row["conditional_delay_reportable"]
    assert np.isnan(row["mtd"]) and np.isnan(row["mtr"])


def test_add_cd_moa_metrics_withholds_mtd_and_mtr_under_the_reporting_criterion():
    saved = pd.DataFrame({
        "null_n_false_alarms": [2, 2, 2],
        "null_active_samples": [20_000, 20_000, 20_000],
        "null_poisson_ucb_per_1000": [0.3, 0.3, 0.3],
        "detection_rate": [0.04, 0.9, 0.0],
        "mean_first_delay_raw": [12.0, 80.0, np.nan],
        "conditional_delay_reportable": [False, True, False],
    })
    out = add_cd_moa_metrics(saved)
    assert np.isnan(out.loc[0, ["mtd", "mtr", "mtr_lower_bound"]].astype(float)).all()
    assert out.loc[0, "mdr"] == pytest.approx(0.96)
    assert out.loc[0, "mtfa"] == 10_000
    assert out.loc[1, "mtd"] == 80.0
    assert out.loc[1, "mtr"] == pytest.approx(10_000 / 80 * 0.9)
    assert out.loc[2, "mtr"] == 0.0
