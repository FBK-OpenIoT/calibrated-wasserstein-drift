"""How small is the IQR of the distance history when the Wasserstein detector alarms?

The Wasserstein score divides the excess of the current distance over Tukey's
fence by the interquartile range I_t of the distance history. A tiny but positive I_t could
turn a small excess into a large score, whereas I_t = 0 gives a score of zero.

The distance D_t and the quartiles of its history depend only on the window
size, not on the threshold or the alarm state. Each stream is therefore run
once, recording (D_t, q1_t, q3_t) at every scored step, and the alarm sequence
is replayed offline for the original score and for a floored score

    s_t = (D_t - q3_t - 1.5 I_t) / max(I_t, eps * q3_t)     if D_t > q3_t + 1.5 I_t,

which removes both the amplification by a tiny I_t and the jump at I_t = 0.
For every eps the threshold is re-matched to the false-alarm budget on the
calibration streams with the benchmark's exact rule
(``evaluation.budget_matched_threshold``), and detection, delay and placebo
detection on the test and held-out null streams are compared with eps = 0.
The replay with eps = 0 must reproduce the detector's own alarms exactly.

Usage (from the repository root):

    uv run python -m experiments.iqr_diagnostic            # synthetic + soil
    uv run python -m experiments.iqr_diagnostic --skip-synthetic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from wasserstein_score.benchmark_protocol import (
    DETECTION_HORIZON,
    DRIFT_AT,
    FALSE_ALARM_BUDGET_PER_1000,
    FALSE_ALARM_CONFIDENCE,
    MAX_WINDOW_SIZE,
    N_TEST_STREAMS,
    NUM_MODEL_TEST_POINTS,
    NUM_TRAINING_POINTS,
    STARTING_IDX,
)
from wasserstein_score.evaluation import (
    _poisson_rate_upper_bound,
    _warmup_length,
    excursion_maxima,
)
from wasserstein_score.helper_functions import (
    benchmark_datasets,
    build_model_df,
    get_model,
    held_out_null_streams,
)
from wasserstein_score.wasserstein_drift_detector import WassersteinDriftDetector

EPSILONS = (0.0, 0.001, 0.01, 0.05, 0.1)

# Recorded synthetic thresholds at W = 1000. These check the replay at eps = 0.
PAPER_THETA = {
    "Linear Abrupt": 1.7752,
    "Friedman F1 → F2 Switch": 1.7330,
    "Friedman F2 → F1 Switch": 1.8262,
    "River Friedman Dataset": 1.9498,
    "Bimodal Shift": 1.8915,
}

SOIL_RUN = Path("data/soil_moisture/paper_run")
SOIL_SITES = ("A", "B", "C", "D")
SOIL_MONITOR = ("2023-01-01", "2025-12-30")
SOIL_BUDGET = 2.38


# ---------------------------------------------------------------------------
# Recording and replay
# ---------------------------------------------------------------------------

class _RecordingDetector(WassersteinDriftDetector):
    """The benchmark detector, also recording D_t and the history quartiles."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace: list[tuple[int, float, float, float]] = []

    def _check_drift_detected(self, values, threshold_drift_score):
        score, alarm = super()._check_drift_detected(values, threshold_drift_score)
        if len(values) >= 2:
            historical = values[:-1]
            q1 = np.percentile(historical, 25)
            q3 = np.percentile(historical, 75)
            self.trace.append((self.current_index, float(values[-1]), float(q1), float(q3)))
        return score, alarm


def record(series: np.ndarray, window: int, theta: float) -> dict:
    """Run the detector once; return its alarms and the per-step trace."""
    detector = _RecordingDetector(
        window_size=window, threshold_drift_score=theta, starting_idx=STARTING_IDX,
    )
    alarms = []
    for i, x in enumerate(series):
        detector.update(x)
        if detector.drift_detected:
            alarms.append(STARTING_IDX + i)
    trace = np.asarray(detector.trace, dtype=float).reshape(-1, 4)
    return {"alarms": np.asarray(alarms, dtype=int), "trace": trace}


def scores(trace: np.ndarray, eps: float) -> np.ndarray:
    """Drift score at every scored step, with the IQR floored at eps * q3."""
    d, q1, q3 = trace[:, 1], trace[:, 2], trace[:, 3]
    iqr = q3 - q1
    denom = np.maximum(iqr, eps * q3) if eps > 0 else iqr
    fence = q3 + 1.5 * iqr
    active = (denom > 0) & (d > fence)
    out = np.zeros_like(d)
    out[active] = (d[active] - fence[active]) / denom[active]
    return out


def replay(trace: np.ndarray, s: np.ndarray, theta: float) -> np.ndarray:
    """Alarm indices under hysteresis (one alarm per excursion, re-arm at 0)."""
    alarms, armed = [], True
    for index, score in zip(trace[:, 0].astype(int), s):
        if armed:
            if score > theta:
                alarms.append(index)
                armed = False
        elif score == 0:
            armed = True
    return np.asarray(alarms, dtype=int)


def matched_threshold(calib: list[dict], s_calib: list[np.ndarray], lengths: list[int],
                      warmup: int, budget: float) -> tuple[float, int, bool]:
    """Lowest threshold meeting the budget, as in ``budget_matched_threshold``."""
    exposure = int(sum(n - warmup for n in lengths))
    maxima = np.sort(np.concatenate([excursion_maxima(s) for s in s_calib]))[::-1]

    def ucb(k):
        return _poisson_rate_upper_bound(k, exposure, FALSE_ALARM_CONFIDENCE)

    met = ucb(0) <= budget
    k = 0
    while met and ucb(k + 1) <= budget:
        k += 1
    theta = float(maxima[k]) if len(maxima) > k else 0.0
    n_alarms = int(np.sum(maxima > theta))
    return theta, n_alarms, bool(ucb(n_alarms) <= budget)


def alarm_rows(trace: np.ndarray, alarms: np.ndarray, s: np.ndarray, **labels) -> list[dict]:
    """IQR statistics at each alarm, relative to q3 and to the stream's median IQR."""
    iqr_all = trace[:, 3] - trace[:, 2]
    median_iqr = float(np.median(iqr_all)) if len(iqr_all) else np.nan
    position = {int(i): k for k, i in enumerate(trace[:, 0].astype(int))}
    rows = []
    for index in alarms:
        k = position[int(index)]
        _, d, q1, q3 = trace[k]
        iqr = q3 - q1
        rows.append(dict(
            labels, index=int(index), distance=d, q3=q3, iqr=iqr,
            iqr_over_q3=iqr / q3 if q3 > 0 else np.nan,
            iqr_over_median_iqr=iqr / median_iqr if median_iqr > 0 else np.nan,
            excess_over_q3=(d - q3 - 1.5 * iqr) / q3 if q3 > 0 else np.nan,
            score=s[k],
        ))
    return rows


def stream_summary(trace: np.ndarray, **labels) -> dict:
    iqr = trace[:, 3] - trace[:, 2]
    q3 = trace[:, 3]
    rel = np.divide(iqr, q3, out=np.full_like(iqr, np.nan), where=q3 > 0)
    return dict(
        labels, scored_steps=len(iqr), iqr_zero_steps=int(np.sum(iqr == 0)),
        q3_zero_steps=int(np.sum(q3 == 0)),
        min_iqr_over_q3=float(np.nanmin(rel)) if len(rel) else np.nan,
        p001_iqr_over_q3=float(np.nanquantile(rel, 0.001)) if len(rel) else np.nan,
        p01_iqr_over_q3=float(np.nanquantile(rel, 0.01)) if len(rel) else np.nan,
        median_iqr_over_q3=float(np.nanmedian(rel)) if len(rel) else np.nan,
    )


# ---------------------------------------------------------------------------
# One family of streams: calibration, test scenarios, held-out nulls
# ---------------------------------------------------------------------------

def analyse_family(label: str, calib: list[np.ndarray], tests: dict[str, list[np.ndarray]],
                   nulls: list[np.ndarray], window: int, budget: float,
                   drift_at: int | None, horizon: int | None, n_jobs: int,
                   reference_theta: float | None = None,
                   reference_alarms: dict | None = None) -> dict:
    warmup = _warmup_length("wasserstein", {"window_size": window})
    lengths = [len(s) for s in calib]

    # Threshold at eps = 0 from the trace itself; it must match the benchmark.
    def run_all(streams, theta):
        return Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(record)(np.asarray(s, dtype=float), window, theta) for s in streams
        )

    probe = run_all(calib, np.inf)
    theta0, n0, met0 = matched_threshold(
        probe, [scores(r["trace"], 0.0) for r in probe], lengths, warmup, budget)
    if not met0:
        raise RuntimeError(f"{label}: budget not met at W={window}")
    if reference_theta is not None and abs(theta0 - reference_theta) > 5e-4:
        raise RuntimeError(f"{label}: theta {theta0:.4f} != reference {reference_theta:.4f}")

    groups = {"calibration": run_all(calib, theta0)}
    for name, streams in tests.items():
        groups[f"test:{name}"] = run_all(streams, theta0)
    if nulls:
        groups["null"] = run_all(nulls, theta0)

    # Replay with eps = 0 must equal the detector's own alarms.
    for kind, results in groups.items():
        for r in results:
            again = replay(r["trace"], scores(r["trace"], 0.0), theta0)
            if not np.array_equal(again, r["alarms"]):
                raise RuntimeError(f"{label}/{kind}: replay differs from detector")
    if reference_alarms is not None:
        for kind, expected in reference_alarms.items():
            got = [r["alarms"].tolist() for r in groups[kind]]
            if got != expected:
                raise RuntimeError(f"{label}/{kind}: alarms differ from the archived four-site run")

    alarms, summaries, effects = [], [], []
    for kind, results in groups.items():
        for sid, r in enumerate(results):
            summaries.append(stream_summary(r["trace"], family=label, kind=kind, stream=sid))
            alarms.extend(alarm_rows(r["trace"], r["alarms"], scores(r["trace"], 0.0),
                                     family=label, kind=kind, stream=sid))

    for eps in EPSILONS:
        s_cal = [scores(r["trace"], eps) for r in groups["calibration"]]
        theta, n_cal, met = matched_threshold(groups["calibration"], s_cal, lengths,
                                              warmup, budget)
        for kind, results in groups.items():
            changed = added = removed = 0
            detected = delays = None
            det, dly = [], []
            for r in results:
                new = replay(r["trace"], scores(r["trace"], eps), theta)
                old = r["alarms"]
                a, b = set(new.tolist()), set(old.tolist())
                added += len(a - b)
                removed += len(b - a)
                changed += a != b
                if drift_at is not None and kind != "calibration":
                    hits = new[(new >= drift_at) & (new < drift_at + horizon)]
                    det.append(len(hits) > 0)
                    if len(hits):
                        dly.append(int(hits[0] - drift_at))
            if det:
                detected = float(np.mean(det))
                delays = float(np.median(dly)) if dly else np.nan
            effects.append(dict(
                family=label, kind=kind, eps=eps, theta=theta,
                calibration_alarms=n_cal, budget_met=met, streams=len(results),
                streams_changed=int(changed), alarms_added=added, alarms_removed=removed,
                detection_rate=detected, median_delay=delays,
            ))
    return {"alarms": alarms, "summaries": summaries, "effects": effects, "theta": theta0}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def synthetic_families():
    for label, generator, kwargs in benchmark_datasets():
        X_tr, y_tr, X_cal, y_cal, X_test, y_test = generator(**kwargs)
        X_null, y_null = held_out_null_streams(generator, N_TEST_STREAMS, **kwargs)
        model = get_model(build_model_df(X_tr, y_tr), NUM_TRAINING_POINTS,
                          NUM_MODEL_TEST_POINTS, range(X_tr.shape[1]), "target")

        def sq(X, y):
            return [(model.predict(X[i]) - y[i]) ** 2 for i in range(len(X))]

        yield label, sq(X_cal, y_cal), {k: sq(X_test[k], y_test[k]) for k in X_test}, \
            sq(X_null, y_null)


def soil_families(run_dir: Path):
    alarms = pd.read_csv(run_dir / "alarms.csv")
    for target in ("ifs", "era5_land"):
        params = json.loads((run_dir / f"{target}_params.json").read_text())["wasserstein"]
        calib, monitor, expected = [], {}, []
        for site in SOIL_SITES:
            frame = pd.read_csv(run_dir / f"{target}_{site}_residuals.csv",
                                parse_dates=["date"], index_col="date")
            calib.append(frame.loc[frame.split == "calibration",
                                   "normalized_squared_error"].to_numpy())
            monitor[site] = [frame.loc[SOIL_MONITOR[0]:SOIL_MONITOR[1],
                                       "normalized_squared_error"].to_numpy()]
            rows = alarms[(alarms.target == target) & (alarms.site == site)
                          & (alarms.algorithm == "wasserstein")]
            expected.append(sorted(rows["index"].astype(int).tolist()))
        yield target, calib, monitor, int(params["window_size"]), \
            float(params["threshold_drift_score"]), expected


# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/diagnostics/iqr"))
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--skip-soil", action="store_true")
    parser.add_argument("--soil-run", type=Path, default=SOIL_RUN)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    alarms, summaries, effects = [], [], []

    if not args.skip_synthetic:
        for label, calib, tests, nulls in synthetic_families():
            print(f"[synthetic] {label}", flush=True)
            out = analyse_family(label, calib, tests, nulls, MAX_WINDOW_SIZE,
                                 FALSE_ALARM_BUDGET_PER_1000, DRIFT_AT, DETECTION_HORIZON,
                                 args.n_jobs, reference_theta=PAPER_THETA[label])
            print(f"  theta(eps=0) = {out['theta']:.4f} (reference {PAPER_THETA[label]})")
            alarms += out["alarms"]
            summaries += out["summaries"]
            effects += out["effects"]

    if not args.skip_soil:
        for target, calib, monitor, window, theta, expected in soil_families(args.soil_run):
            print(f"[soil] {target}: W={window}, theta={theta:.4f}", flush=True)
            # Monitoring streams per site are passed as separate "test" groups;
            # they carry no detection horizon (no synthetic change point).
            out = analyse_family(f"soil:{target}", calib, monitor, [], window, SOIL_BUDGET,
                                 None, None, args.n_jobs, reference_theta=theta,
                                 reference_alarms={f"test:{s}": [e] for s, e in
                                                   zip(SOIL_SITES, expected)})
            alarms += out["alarms"]
            summaries += out["summaries"]
            effects += out["effects"]

    alarms = pd.DataFrame(alarms)
    summaries = pd.DataFrame(summaries)
    effects = pd.DataFrame(effects)
    alarms.to_csv(args.output / "alarms_iqr.csv", index=False)
    summaries.to_csv(args.output / "stream_iqr_summary.csv", index=False)
    effects.to_csv(args.output / "floor_effect.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n## IQR at alarms (relative to q3 and to the stream's median IQR)")
    print(alarms.groupby(["family", "kind"])[["iqr_over_q3", "iqr_over_median_iqr", "score"]]
          .agg(["count", "min", "median"]).round(4).to_string())
    print("\n## Steps with IQR = 0 or q3 = 0, and smallest relative IQR, per family")
    print(summaries.groupby("family")[["scored_steps", "iqr_zero_steps", "q3_zero_steps",
                                      "min_iqr_over_q3", "p001_iqr_over_q3"]]
          .agg({"scored_steps": "sum", "iqr_zero_steps": "sum", "q3_zero_steps": "sum",
                "min_iqr_over_q3": "min", "p001_iqr_over_q3": "min"}).to_string())
    print("\n## Effect of the floor (threshold re-matched to the budget at each eps)")
    print(effects.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
