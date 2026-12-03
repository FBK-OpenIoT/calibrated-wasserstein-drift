import numpy as np
import pandas as pd
import pytest

from experiments import ramp_sweep
from wasserstein_score import benchmark_protocol
from wasserstein_score.helper_functions import (
    abrupt_linear_drift_stream,
    friedman_f1_f2_switch,
    held_out_null_streams,
    ramp_weights,
)

SMALL = dict(n=300, drift_at=200, n_test_streams=2, n_calibrations_streams=2)
GENERATORS = [abrupt_linear_drift_stream, friedman_f1_f2_switch]


def test_ramp_weights_rise_linearly_from_the_drift_point():
    a = ramp_weights(10, drift_at=4, ramp_length=4)
    np.testing.assert_allclose(a, [0, 0, 0, 0, 0, 0.25, 0.5, 0.75, 1, 1])
    np.testing.assert_array_equal(ramp_weights(6, 3), [0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError):
        ramp_weights(10, 4, -1)


@pytest.mark.parametrize("generator", GENERATORS)
def test_ramp_changes_only_the_post_drift_test_branch(generator):
    abrupt = generator(**SMALL, scenario_name="s")
    ramp = generator(**SMALL, scenario_name="s", ramp_length=40)

    # Training and calibration data are identical.
    for a, r in zip(abrupt[:4], ramp[:4]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(r))
    for X_a, X_r in zip(abrupt[4]["s"], ramp[4]["s"]):
        np.testing.assert_array_equal(X_a, X_r)
    # Test targets agree before the drift and once the ramp is complete,
    # and differ during the ramp.
    tau, end = SMALL["drift_at"], SMALL["drift_at"] + 40
    for y_a, y_r in zip(abrupt[5]["s"], ramp[5]["s"]):
        np.testing.assert_allclose(y_r[:tau], y_a[:tau])
        np.testing.assert_allclose(y_r[end:], y_a[end:])
        assert not np.allclose(y_r[tau + 1:end], y_a[tau + 1:end])


def test_linear_ramp_blends_the_two_concepts():
    _, _, _, _, X, y_abrupt = abrupt_linear_drift_stream(**SMALL, noise=0.0, scenario_name="s")
    _, _, _, _, _, y_ramp = abrupt_linear_drift_stream(
        **SMALL, noise=0.0, scenario_name="s", ramp_length=100
    )
    tau, mid = SMALL["drift_at"], SMALL["drift_at"] + 50
    rng = np.random.default_rng(0)
    w1, w2 = rng.uniform(-1, 1, 10), rng.uniform(-1, 1, 10)
    x = X["s"][0][mid]
    assert y_ramp["s"][0][mid] == pytest.approx(0.5 * x @ w1 + 0.5 * x @ w2)
    assert y_abrupt["s"][0][mid] == pytest.approx(x @ w2)
    assert y_ramp["s"][0][tau] == pytest.approx(X["s"][0][tau] @ w1)


@pytest.mark.parametrize("generator", GENERATORS)
def test_ramp_keeps_the_held_out_drift_free_streams(generator):
    kwargs = dict(SMALL, scenario_name="s")
    X_a, y_a = held_out_null_streams(generator, 2, **kwargs)
    X_r, y_r = held_out_null_streams(generator, 2, **dict(kwargs, ramp_length=100))
    for a, r in zip(X_a + y_a, X_r + y_r):
        np.testing.assert_array_equal(a, r)


def test_ramp_families_are_the_main_benchmark_ones_and_horizons_fit():
    families = ramp_sweep.ramp_families()
    assert [g for _, g, _ in families] == GENERATORS
    for _, _, kwargs in families:
        assert kwargs["drift_at"] == benchmark_protocol.DRIFT_AT
        assert kwargs["n"] == benchmark_protocol.NUM_DATAPOINTS
    longest = benchmark_protocol.DRIFT_AT + ramp_sweep.ramp_horizon(max(ramp_sweep.RAMP_LENGTHS))
    assert longest <= benchmark_protocol.NUM_DATAPOINTS
    assert ramp_sweep.ramp_horizon(250) == 250 + benchmark_protocol.DETECTION_HORIZON


def test_ramp_sweep_calibrates_once_and_evaluates_each_ramp(monkeypatch):
    class ZeroModel:
        def predict(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr(ramp_sweep, "get_model", lambda *args: ZeroModel())
    calls = []

    def calibrate(**kwargs):
        calls.append(("calibrate", kwargs["detection_horizon"], tuple(kwargs["test_streams"])))
        assert len(kwargs["null_streams"]) == benchmark_protocol.N_TEST_STREAMS
        test_df = pd.DataFrame([dict(scenario="s", algorithm="ph", detection_rate=1.0)])
        calib_df = pd.DataFrame([dict(algorithm="ph", selected=True)])
        return {"ph": {"threshold": 1.0}}, calib_df, test_df, pd.DataFrame([dict(stream_id=0)])

    def evaluate(**kwargs):
        (name,) = kwargs["test_streams"]
        calls.append(("evaluate", kwargs["detection_horizon"], name))
        assert len(kwargs["null_streams"]) == benchmark_protocol.N_TEST_STREAMS
        assert kwargs["calibration_results"] is not None
        assert kwargs["best_params"] == {"ph": {"threshold": 1.0}}
        frame = pd.DataFrame([dict(scenario=name, algorithm="ph", detection_rate=0.5)])
        return frame, pd.DataFrame([dict(stream_id=0)])

    monkeypatch.setattr(ramp_sweep, "calibrate_and_test", calibrate)
    monkeypatch.setattr(ramp_sweep, "evaluate_with_params", evaluate)

    results, per_stream = ramp_sweep.run_ramp_sweep(
        "Linear", abrupt_linear_drift_stream,
        dict(n=2_000, drift_at=500, n_test_streams=2, n_calibrations_streams=2,
             noise=0.1, scenario_name="s"),
        ramp_lengths=(100, 400), rescale=True,
    )
    h = benchmark_protocol.DETECTION_HORIZON
    assert calls == [
        ("calibrate", h, ("s",)),
        ("evaluate", 100 + h, "s_ramp100"),
        ("evaluate", 400 + h, "s_ramp400"),
    ]
    assert list(results["ramp_length"]) == [0, 100, 400]
    assert list(per_stream["ramp_length"]) == [0, 100, 400]
    assert set(results["dataset"]) == {"Linear"}
    assert set(results["signal_normalization"]) == {"pooled_calibration_median"}


def test_ramp_sweep_rejects_non_positive_ramps():
    with pytest.raises(ValueError, match="positive"):
        ramp_sweep.run_ramp_sweep("x", abrupt_linear_drift_stream, dict(SMALL), ramp_lengths=(0,))
