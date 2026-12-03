"""Draw the multi-site soil-case overview: alarms of every detector at every site.

From the repository root:
    uv run --extra research --extra figures python -m experiments.plot_soil_sites_overview \
        --run-dir data/soil_moisture/sites25/forecast_run \
        --output data/soil_moisture/sites25/forecast_run/diagnostics/soil_sites_overview.pdf

One row per site, sorted by the drop in the median IFS-ERA5-Land difference after
the upgrade (largest first). Each row holds one marker lane per detector for the IFS
target, shading for post-upgrade days on which the smoothed difference is below the
site's episode threshold, and grey bands for the first post-upgrade summer
(12 November 2024 - 30 September 2025) and the same calendar window a year earlier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.plot_soil_moisture import COLOURS, LABELS, SHADE, below_threshold_spans

ALGORITHMS = ("wasserstein", "kswin", "adwin", "ph")
MARKERS = {"wasserstein": "o", "kswin": "^", "adwin": "s", "ph": "D"}
UPGRADE = pd.Timestamp("2024-11-12")
SUMMER_END = pd.Timestamp("2025-09-30")
MONITOR_START, MONITOR_END = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-30")
WINDOW_SHADE, PLACEBO_SHADE = "0.88", "0.95"


def plot(run_dir: Path, sites_file: Path, info_file: Path | None, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import Patch

    alarms = pd.read_csv(run_dir / "alarms.csv", parse_dates=["date"])
    alarms = alarms[alarms.target == "ifs"]
    gaps = pd.read_csv(run_dir / "target_gaps.csv", parse_dates=["date"])
    gaps["below_threshold"] = gaps.below_threshold.astype(str).str.lower() == "true"
    summary = pd.read_csv(run_dir / "target_gap_summary.csv").pivot(index="site", columns="period",
                                                                     values="median")
    order = (summary["before"] - summary["after"]).sort_values(ascending=False).index.tolist()
    sites = json.loads(sites_file.read_text(encoding="utf-8"))
    info = json.loads(info_file.read_text(encoding="utf-8")) if info_file and info_file.exists() else {}

    lane = 1.0 / (len(ALGORITHMS) + 1)
    figure_height = 0.275 * len(order) + 1.15
    figure, ax = plt.subplots(figsize=(6.3, figure_height))
    prior_end = SUMMER_END - pd.DateOffset(years=1)
    ax.axvspan(UPGRADE - pd.DateOffset(years=1), prior_end,
               color=PLACEBO_SHADE, linewidth=0, zorder=0)
    ax.axvspan(UPGRADE, SUMMER_END, color=WINDOW_SHADE, linewidth=0, zorder=0)
    for end in (prior_end, SUMMER_END):
        ax.annotate("30 Sep", xy=(end, 1), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8, color="0.25")
    labels = []
    for row, site in enumerate(order):
        base = len(order) - 1 - row
        for start, end in below_threshold_spans(gaps, site):
            ax.fill_between([start, end], base + 0.04, base + 0.96, color=SHADE, alpha=0.8,
                            linewidth=0, zorder=1)
        for k, algorithm in enumerate(ALGORITHMS):
            dates = alarms[(alarms.site == site) & (alarms.algorithm == algorithm)].date
            center = base + 1 - (k + 1) * lane
            ax.plot(dates, [center] * len(dates), linestyle="none", marker=MARKERS[algorithm],
                    markersize=3.7, color=COLOURS[algorithm], markeredgecolor="0.18",
                    markeredgewidth=0.35, zorder=3)
        ax.axhline(base, color="0.78", linewidth=0.5, zorder=2)
        _, latitude, longitude = sites[site]
        country = info.get(site, {}).get("country", "")
        labels.append((base + 0.5, f"{site} {country} ({latitude:.1f}, {longitude:.1f})"))
    ax.axvline(UPGRADE, color="0.45", linestyle="--", linewidth=0.8, zorder=4)
    ax.set_yticks([y for y, _ in labels], [text for _, text in labels])
    ax.tick_params(axis="y", length=0, labelsize=9)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_ylim(0, len(order))
    ax.set_xlim(MONITOR_START, MONITOR_END + pd.Timedelta(days=1))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    detector_handles = [
        Line2D([], [], linestyle="none", marker=MARKERS[a], markersize=5,
               markeredgecolor="0.18", markeredgewidth=0.35, color=COLOURS[a], label=LABELS[a])
        for a in ALGORITHMS
    ]
    context_handles = [
        Line2D([], [], color="0.45", linestyle="--", linewidth=0.8, label="IFS upgrade"),
        (Patch(color=PLACEBO_SHADE), Patch(color=WINDOW_SHADE)),
        Patch(color=SHADE, label="Below threshold"),
    ]
    figure.legend(handles=detector_handles, loc="upper center", ncol=4, fontsize=9,
                  frameon=False, columnspacing=1.4, handletextpad=0.45)
    figure.legend(context_handles, ["IFS upgrade", "Season-matched comparison windows",
                                    "Below threshold"],
                  loc="upper center", ncol=3, fontsize=9, frameon=False,
                  columnspacing=1.4, handletextpad=0.45,
                  bbox_to_anchor=(0.5, 1.0 - 0.28 / figure_height),
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.65 / figure_height))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    figure.savefig(output.with_suffix(".png"), dpi=200)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=Path("data/soil_moisture/sites25/forecast_run"))
    parser.add_argument("--sites-file", type=Path, default=Path("experiments/soil_sites25.json"))
    parser.add_argument("--info-file", type=Path, default=Path("experiments/soil_sites25_info.json"),
                        help="Optional JSON {site: {country: ...}} for the row labels")
    parser.add_argument("--output", type=Path,
                        default=Path("data/soil_moisture/sites25/forecast_run/diagnostics/soil_sites_overview.pdf"))
    args = parser.parse_args(argv)
    try:
        plot(args.run_dir, args.sites_file, args.info_file, args.output)
    except ImportError as exc:
        raise SystemExit("Plotting needs matplotlib: add --extra figures") from exc
    print(f"Saved {args.output} and {args.output.with_suffix('.png')}")


if __name__ == "__main__":
    main()
