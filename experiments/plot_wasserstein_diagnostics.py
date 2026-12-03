"""Draw the Wasserstein detector's internals around the IFS upgrade, from a completed soil run.

From the repository root:
    uv run --extra research --extra figures python -m experiments.plot_wasserstein_diagnostics \
        --run-dir data/soil_moisture/sites25/forecast_run --sites B A Y R \
        --output data/soil_moisture/sites25/forecast_run/diagnostics/soil_wasserstein_diagnostics.pdf

Replays the run's calibrated IFS Wasserstein detector day by day on each site's
monitoring stream, recording its distance D_t, the Tukey fence Q3 + 1.5 IQR it is
scored against and the drift score, and checks the replayed alarms against the
run's alarms.csv. One column per site; rows: smoothed IFS-ERA5-Land difference,
30-day median normalized squared residual, distance and fence, drift score with
the calibrated threshold and the Wasserstein and Page-Hinkley alarms. The shaded
band marks the evaluation window from the upgrade to the end of the first
post-upgrade summer. Per-day traces and a per-site summary are written next to
the figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.plot_soil_moisture import COLOURS, LABELS, SHADE, SMOOTHING_DAYS, below_threshold_spans
from wasserstein_score import WassersteinDriftDetector

UPGRADE = pd.Timestamp("2024-11-12")
MONITOR_START, MONITOR_END = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-30")
SUMMER_END = pd.Timestamp("2025-09-30")
WINDOW_SHADE = "0.92"


def replay(stream: pd.Series, window: int, theta: float) -> pd.DataFrame:
    """Day-by-day distance, fence, score and alarm of a fresh detector on ``stream``."""
    detector = WassersteinDriftDetector(window_size=window, threshold_drift_score=theta)
    rows = []
    for day, value in stream.items():
        detector.update(value)
        distance = fence = score = np.nan
        tested = (len(detector.datastream) == 2 * window
                  and detector.wasserstein_scores and detector.wasserstein_scores[-1][0] == detector.current_index)
        if tested:
            values = np.asarray(detector.wasserstein_scores)[:, 1]
            distance = values[-1]
            if len(values) >= detector.score_history and len(values) >= 2:
                q1, q3 = np.percentile(values[:-1], [25, 75])
                fence = q3 + 1.5 * (q3 - q1)
                score = detector.current_drift_score
        rows.append(dict(date=day, residual=value, distance=distance, fence=fence, score=score,
                         alarm=detector.drift_detected))
    return pd.DataFrame(rows).set_index("date")


def plot(run_dir: Path, sites: list[str], output: Path) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    params = json.loads((run_dir / "ifs_params.json").read_text(encoding="utf-8"))["wasserstein"]
    window, theta = int(params["window_size"]), float(params["threshold_drift_score"])
    alarms = pd.read_csv(run_dir / "alarms.csv", parse_dates=["date"])
    alarms = alarms[alarms.target == "ifs"]
    gaps = pd.read_csv(run_dir / "target_gaps.csv", parse_dates=["date"])
    gaps["below_threshold"] = gaps.below_threshold.astype(str).str.lower() == "true"

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8})
    figure, axes = plt.subplots(4, len(sites), figsize=(7.0, 7.2), sharex=True, squeeze=False)
    summary = []
    for column, site in enumerate(sites):
        residuals = pd.read_csv(run_dir / f"ifs_{site}_residuals.csv", index_col=0, parse_dates=True)
        trace = replay(residuals.loc[MONITOR_START:MONITOR_END, "normalized_squared_error"], window, theta)
        replayed = set(trace.index[trace.alarm])
        recorded = set(alarms[(alarms.algorithm == "wasserstein") & (alarms.site == site)].date)
        if replayed != recorded:
            raise ValueError(f"site {site}: replayed alarms {sorted(replayed)} differ from alarms.csv")
        trace.to_csv(output.parent / f"wasserstein_trace_{site}.csv")

        gap = gaps[gaps.site == site].set_index("date")
        ph = alarms[(alarms.algorithm == "ph") & (alarms.site == site)].date
        ax_gap, ax_res, ax_dist, ax_score = axes[:, column]
        for ax in axes[:, column]:
            ax.axvspan(UPGRADE, SUMMER_END, color=WINDOW_SHADE, linewidth=0, zorder=0)
            ax.axvline(UPGRADE, color="0.45", linestyle="--", linewidth=0.8)
            ax.grid(axis="y", color="0.9", linewidth=0.5)
        for start, end in below_threshold_spans(gaps, site):
            ax_gap.axvspan(start, end, color=SHADE, alpha=0.8, linewidth=0)
        ax_gap.plot(gap.index, gap.smoothed_gap, color="black", linewidth=0.9)
        ax_gap.axhline(gap.threshold.iloc[0], color="black", linestyle=":", linewidth=0.8)
        ax_gap.set_title(f"Site {site}")
        ax_res.plot(trace.index, trace.residual.rolling(SMOOTHING_DAYS, min_periods=SMOOTHING_DAYS).median(),
                    color="black", linewidth=0.9)
        ax_res.set_yscale("log")
        ax_dist.plot(trace.index, trace.distance, color=COLOURS["wasserstein"], linewidth=0.8)
        ax_dist.plot(trace.index, trace.fence, color="black", linestyle="--", linewidth=0.8)
        ax_score.plot(trace.index, trace.score, color=COLOURS["wasserstein"], linewidth=0.8)
        ax_score.axhline(theta, color="black", linestyle=":", linewidth=0.8)
        # Headroom above both the threshold and the highest score keeps the alarm ticks clear.
        top = max(theta, np.nanmax(trace.score.to_numpy())) * 1.45
        ax_score.set_ylim(-0.03 * top, top)
        transform = ax_score.get_xaxis_transform()
        ax_score.vlines(trace.index[trace.alarm], 0.86, 0.98, transform=transform,
                        color=COLOURS["wasserstein"], linewidth=1.4)
        ax_score.vlines(ph, 0.72, 0.84, transform=transform, color=COLOURS["ph"], linewidth=1.4)

        before = trace.loc[:UPGRADE - pd.Timedelta(days=1)].dropna(subset=["fence"])
        after = trace.loc[UPGRADE:].dropna(subset=["fence"])
        summary.append(dict(
            site=site, window_days=window, theta=theta,
            residual_median_before=before.residual.median(), residual_median_after=after.residual.median(),
            distance_mean_before=before.distance.mean(), distance_mean_after=after.distance.mean(),
            fence_mean_before=before.fence.mean(), fence_mean_after=after.fence.mean(),
            share_above_fence_before=(before.distance > before.fence).mean(),
            share_above_fence_after=(after.distance > after.fence).mean(),
            max_score_after=after.score.max(),
            wasserstein_alarms_before=int(before.alarm.sum()), wasserstein_alarms_after=int(after.alarm.sum()),
            ph_alarms_after=int((ph >= UPGRADE).sum()),
        ))

    for row, label in enumerate(["IFS − ERA5-Land\n30-day mean (m³ m⁻³)", "squared residual,\n30-day median",
                                 "Wasserstein distance", f"drift score\n(W = {window} days)"]):
        axes[row, 0].set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlim(MONITOR_START, MONITOR_END + pd.Timedelta(days=1))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.tick_params(axis="x", labelrotation=90)
    handles = [
        Line2D([], [], color="0.45", linestyle="--", linewidth=0.8, label="IFS upgrade"),
        Patch(color=WINDOW_SHADE, label="upgrade to end of first summer"),
        Patch(color=SHADE, label="difference below episode threshold"),
        Line2D([], [], color=COLOURS["wasserstein"], linewidth=0.8, label="distance $D_t$ / drift score"),
        Line2D([], [], color="black", linestyle="--", linewidth=0.8, label="fence $Q_3 + 1.5\\,$IQR"),
        Line2D([], [], color="black", linestyle=":", linewidth=0.8, label=f"threshold θ = {theta:.2f}"),
        Line2D([], [], color=COLOURS["wasserstein"], linewidth=1.4, label=f"{LABELS['wasserstein']} alarm"),
        Line2D([], [], color=COLOURS["ph"], linewidth=1.4, label=f"{LABELS['ph']} alarm"),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    figure.savefig(output.with_suffix(".png"), dpi=200)
    plt.close(figure)
    table = pd.DataFrame(summary)
    table.to_csv(output.parent / "wasserstein_diagnostics_summary.csv", index=False)
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=Path("data/soil_moisture/sites25/forecast_run"))
    parser.add_argument("--sites", nargs="+", default=["B", "A", "Y", "R"])
    parser.add_argument("--output", type=Path,
                        default=Path("data/soil_moisture/sites25/forecast_run/diagnostics/"
                                     "soil_wasserstein_diagnostics.pdf"))
    args = parser.parse_args(argv)
    try:
        table = plot(args.run_dir, args.sites, args.output)
    except ImportError as exc:
        raise SystemExit("Plotting needs matplotlib: add --extra figures") from exc
    print(table.round(3).to_string(index=False))
    print(f"Saved {args.output} and {args.output.with_suffix('.png')}")


if __name__ == "__main__":
    main()
