"""Gradual-drift (linear ramp) scenarios for the linear and Friedman F1 -> F2 families.

From the repository root:
    uv run --extra research python -m experiments.ramp_sweep --rescale

The abrupt switch of each family is replaced by a linear ramp from the
pre-drift to the post-drift concept over ``T_ramp`` samples, starting at the
drift point tau. A stream counts as detected when an alarm falls in
``[tau, tau + T_ramp + DETECTION_HORIZON)``, and delays are measured from tau.

The ramp only enters the post-drift branch of the test streams: training data,
model, calibration streams and held-out drift-free streams are those of the
main benchmark's abrupt scenario. So the detectors are calibrated once per
family, on the abrupt scenario with the main benchmark's protocol (its rows are
reported with ``ramp_length = 0``), and the frozen parameters are evaluated on
every ramp. Unlike in ``severity_sweep.py``, the drift-free streams are
re-evaluated for each ramp, because the false detection rate depends on the
detection horizon.

Writes to ``data/`` (``data/median_rescaled/`` with ``--rescale``):
``ramp_sweep_results.csv`` (one row per family, ramp length and detector, with
the CD-MOA metrics), ``ramp_sweep_per_stream.csv`` and
``ramp_sweep_metadata.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from experiments.run_all_tests import collect_git_provenance
from wasserstein_score import helper_functions as md
from wasserstein_score.benchmark_protocol import (
    ADWIN_BOUNDS,
    BOOTSTRAP_SEED,
    CI_LEVEL,
    DETECTION_HORIZON,
    FALSE_ALARM_BUDGET_PER_1000,
    FALSE_ALARM_CONFIDENCE,
    KSWIN_BOUNDS,
    N_BOOTSTRAP,
    N_OPTUNA_TRIALS,
    N_TEST_STREAMS,
    NUM_MODEL_TEST_POINTS,
    NUM_TRAINING_POINTS,
    OPTUNA_SEED,
    PAGE_HINKLEY_BOUNDS,
    RESCALE_BY_CALIBRATION_MEDIAN,
    RUNNING_ALGORITHMS,
    STARTING_IDX,
    WASSERSTEIN_BOUNDS,
)
from wasserstein_score.evaluation import calibrate_and_test, evaluate_with_params
from wasserstein_score.helper_functions import (
    benchmark_datasets,
    build_model_df,
    get_model,
    held_out_null_streams,
)
from wasserstein_score.normalization import CalibrationMedianNormalizer

OUTPUT_DIR = Path("data")
REPO_ROOT = Path(__file__).resolve().parents[1]
RAMP_LENGTHS = (100, 250, 500, 1000)
# Scenario names, in benchmark_datasets(), of the families that get a ramp.
RAMP_SCENARIOS = ("abrupt_linear", "abrupt_f1_f2")
SUMMARY_COLUMNS = ("detection_rate", "mdr", "mtd", "median_first_delay", "mtr")


def ramp_families() -> list[tuple]:
    """``(label, generator, kwargs)`` of the main benchmark's ramp families."""
    families = [
        entry for entry in benchmark_datasets()
        if entry[2].get("scenario_name") in RAMP_SCENARIOS
    ]
    if len(families) != len(RAMP_SCENARIOS):
        raise ValueError(f"benchmark_datasets() lacks one of {RAMP_SCENARIOS}")
    return families


def ramp_horizon(ramp_length: int) -> int:
    """Detection horizon of a ramp: the ramp itself plus the benchmark horizon."""
    return ramp_length + DETECTION_HORIZON


def build_residuals(model, X_data, y_data) -> list:
    return [(model.predict(X) - y) ** 2 for X, y in zip(X_data, y_data)]


def run_ramp_sweep(
    label: str,
    generator,
    kwargs: dict,
    ramp_lengths=RAMP_LENGTHS,
    rescale: bool = RESCALE_BY_CALIBRATION_MEDIAN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibrate one family on its abrupt scenario, then evaluate every ramp.

    Returns ``(results, per_stream)``; the abrupt reference has ``ramp_length``
    0 and the benchmark horizon.
    """
    if any(length <= 0 for length in ramp_lengths):
        raise ValueError("ramp lengths must be positive")
    drift_at = kwargs["drift_at"]
    scenario = kwargs["scenario_name"]
    md.h2(f"{label}: calibrating on the abrupt scenario")

    X_training, y_training, X_calib, y_calib, X_test, y_test = generator(**kwargs)
    model = get_model(
        build_model_df(X_training, y_training),
        NUM_TRAINING_POINTS, NUM_MODEL_TEST_POINTS, range(X_training.shape[1]), "target",
    )
    calib_residuals = build_residuals(model, X_calib, y_calib)
    test_residuals = build_residuals(model, X_test[scenario], y_test[scenario])
    X_null, y_null = held_out_null_streams(generator, N_TEST_STREAMS, **kwargs)
    null_residuals = build_residuals(model, X_null, y_null)

    normalizer = CalibrationMedianNormalizer.fit(calib_residuals, enabled=rescale)
    calib_residuals = normalizer.transform(calib_residuals)
    null_residuals = normalizer.transform(null_residuals)

    best_params, calib_df, test_df, per_stream_df = calibrate_and_test(
        calibration_streams=calib_residuals,
        test_streams={scenario: normalizer.transform(test_residuals)},
        drift_at=drift_at,
        starting_idx=STARTING_IDX,
        algorithms=RUNNING_ALGORITHMS,
        wasserstein_bounds=WASSERSTEIN_BOUNDS,
        adwin_bounds=ADWIN_BOUNDS,
        kswin_bounds=KSWIN_BOUNDS,
        ph_bounds=PAGE_HINKLEY_BOUNDS,
        n_trials=N_OPTUNA_TRIALS,
        n_bootstrap=N_BOOTSTRAP,
        ci_level=CI_LEVEL,
        bootstrap_seed=BOOTSTRAP_SEED,
        optuna_seed=OPTUNA_SEED,
        false_alarm_budget_per_1000=FALSE_ALARM_BUDGET_PER_1000,
        false_alarm_confidence=FALSE_ALARM_CONFIDENCE,
        detection_horizon=DETECTION_HORIZON,
        null_streams=null_residuals,
        verbose=False,
    )
    results = [test_df.assign(ramp_length=0)]
    per_stream = [per_stream_df.assign(ramp_length=0)]

    for ramp_length in ramp_lengths:
        md.bullet(f"{label}: ramp over {ramp_length} samples (reusing calibration)")
        ramp_kwargs = dict(kwargs, ramp_length=ramp_length)
        _, _, _, _, X_ramp, y_ramp = generator(**ramp_kwargs)
        name = f"{scenario}_ramp{ramp_length}"
        ramp_residuals = normalizer.transform(
            build_residuals(model, X_ramp[scenario], y_ramp[scenario])
        )
        ramp_df, ramp_per_stream = evaluate_with_params(
            test_streams={name: ramp_residuals},
            best_params=best_params,
            drift_at=drift_at,
            starting_idx=STARTING_IDX,
            algorithms=list(best_params),
            n_bootstrap=N_BOOTSTRAP,
            ci_level=CI_LEVEL,
            bootstrap_seed=BOOTSTRAP_SEED,
            detection_horizon=ramp_horizon(ramp_length),
            null_streams=null_residuals,
            calibration_results=calib_df,
            false_alarm_budget_per_1000=FALSE_ALARM_BUDGET_PER_1000,
            false_alarm_confidence=FALSE_ALARM_CONFIDENCE,
            verbose=False,
        )
        results.append(ramp_df.assign(ramp_length=ramp_length))
        per_stream.append(ramp_per_stream.assign(ramp_length=ramp_length))

    def tag(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(
            dataset=label,
            family_scenario=scenario,
            normalization_scale=normalizer.scale,
            signal_normalization=normalizer.method,
        )

    return (
        tag(pd.concat(results, ignore_index=True)),
        tag(pd.concat(per_stream, ignore_index=True)),
    )


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rescale", action=argparse.BooleanOptionalAction,
                        default=RESCALE_BY_CALIBRATION_MEDIAN,
                        help="divide squared errors by the pooled calibration median "
                             "(the paper's setting; default: off)")
    parser.add_argument("--ramp-lengths", nargs="+", type=int, default=list(RAMP_LENGTHS),
                        help=f"ramp lengths in samples (default: {list(RAMP_LENGTHS)})")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: data/, or data/median_rescaled/ with --rescale")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    output_dir = args.output_dir or (
        OUTPUT_DIR / "median_rescaled" if args.rescale else OUTPUT_DIR
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = collect_git_provenance(REPO_ROOT)

    md.h1("Gradual-drift (ramp) scenarios")
    runs = [
        run_ramp_sweep(label, generator, kwargs, args.ramp_lengths, rescale=args.rescale)
        for label, generator, kwargs in ramp_families()
    ]
    results = pd.concat([r for r, _ in runs], ignore_index=True)
    per_stream = pd.concat([p for _, p in runs], ignore_index=True)

    for label, sub in results.groupby("dataset", sort=False):
        for metric in SUMMARY_COLUMNS:
            md.h3(f"{label}: {metric}")
            md.table(sub.pivot(index="ramp_length", columns="algorithm", values=metric))

    files = {
        "results": "ramp_sweep_results.csv",
        "per_stream": "ramp_sweep_per_stream.csv",
        "metadata": "ramp_sweep_metadata.json",
    }
    results.to_csv(output_dir / files["results"], index=False)
    per_stream.to_csv(output_dir / files["per_stream"], index=False)
    metadata = {
        "experiment": "ramp_sweep",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        **provenance,
        "configuration": {
            "ramp_lengths": list(args.ramp_lengths),
            "families": list(RAMP_SCENARIOS),
            "detection_horizon": "ramp_length + " + str(DETECTION_HORIZON),
            "signal_normalization": "pooled_calibration_median" if args.rescale else "none",
            "algorithms": list(RUNNING_ALGORITHMS),
        },
        "outputs": files,
    }
    (output_dir / files["metadata"]).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    md.para(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
