"""Per-site, placebo-date and difference-in-differences analysis of a soil run.

    .venv/bin/python -m experiments.soil_sites_analysis [RUN_DIR]

RUN_DIR defaults to data/soil_moisture/sites25/forecast_run. Uses only the run's
alarms.csv and site_summary.csv (detectors are never reset at the upgrade, so
alarms cover the whole monitoring period). Writes analysis.md and CSVs into RUN_DIR.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

UPGRADE = pd.Timestamp("2024-11-12")
MONITOR_END = pd.Timestamp("2025-12-30")
HORIZON = 42
STEP = 7  # days between placebo dates
ALGORITHMS = ("wasserstein", "kswin", "adwin", "ph")

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/soil_moisture/sites25/forecast_run")
alarms = pd.read_csv(run / "alarms.csv", parse_dates=["date"])
sites = pd.read_csv(run / "site_summary.csv")
site_ids = sorted(sites.site.unique())
lines = [f"# Soil case, {len(site_ids)} sites: per-site analysis\n", f"Run: `{run}`\n"]


def hit(target, algorithm, site, start, days=HORIZON):
    a = alarms[(alarms.target == target) & (alarms.algorithm == algorithm) & (alarms.site == site)]
    window = a[(a.date >= start) & (a.date < start + pd.Timedelta(days=days))]
    return (not window.empty), (window.date.min() - start).days if not window.empty else np.nan


def active_start(target, algorithm, site):
    row = sites[(sites.target == target) & (sites.algorithm == algorithm) & (sites.site == site)].iloc[0]
    return UPGRADE - pd.Timedelta(days=int(row.pre_exposure))


# 1-2. Upgrade detection per site, against placebo dates in the pre-upgrade period.
rows, per_site = [], []
for target in ("ifs", "era5_land"):
    for algorithm in ALGORITHMS:
        real = {s: hit(target, algorithm, s, UPGRADE) for s in site_ids}
        n_real = sum(h for h, _ in real.values())
        delays = [d for h, d in real.values() if h]
        for s, (h, d) in real.items():
            per_site.append(dict(target=target, algorithm=algorithm, site=s, detected=h, delay_days=d))
        # Placebo dates: every STEP days, from the latest detector warm-up end over all
        # sites, to the last date whose window ends before the upgrade.
        first = max(active_start(target, algorithm, s) for s in site_ids)
        last = UPGRADE - pd.Timedelta(days=HORIZON)
        dates = pd.date_range(first, last, freq=f"{STEP}D")
        counts = pd.Series({d: sum(hit(target, algorithm, s, d)[0] for s in site_ids) for d in dates})
        autumn = counts[counts.index.month.isin([9, 10, 11, 12])]
        rows.append(dict(
            target=target, algorithm=algorithm, sites=len(site_ids),
            detected_at_upgrade=n_real, rate_at_upgrade=n_real / len(site_ids),
            median_delay_days=float(np.median(delays)) if delays else np.nan,
            placebo_dates=len(counts), placebo_mean_rate=counts.mean() / len(site_ids),
            placebo_p=(1 + (counts >= n_real).sum()) / (1 + len(counts)),
            autumn_placebo_dates=len(autumn),
            autumn_placebo_mean_rate=autumn.mean() / len(site_ids) if len(autumn) else np.nan,
            autumn_placebo_p=(1 + (autumn >= n_real).sum()) / (1 + len(autumn)) if len(autumn) else np.nan,
        ))
upgrade = pd.DataFrame(rows)
upgrade.to_csv(run / "analysis_upgrade_detection.csv", index=False)
pd.DataFrame(per_site).to_csv(run / "analysis_upgrade_detection_per_site.csv", index=False)

# 3. Per-site rate change and difference-in-differences (IFS minus ERA5-Land control).
s = sites.copy()
s["pre_rate"] = 1000 * s.pre_alarms / s.pre_exposure
s["post_rate"] = 1000 * s.post_alarms / s.post_exposure
s["change"] = s.post_rate - s.pre_rate
wide = s.pivot_table(index=["algorithm", "site"], columns="target", values="change").reset_index()
wide["did"] = wide["ifs"] - wide["era5_land"]
did_rows = []
for algorithm in ALGORITHMS:
    w = wide[wide.algorithm == algorithm]
    ifs_up = int((w.ifs > 0).sum())
    ifs_down = int((w.ifs < 0).sum())
    nz = w.did[w.did != 0]
    did_rows.append(dict(
        algorithm=algorithm,
        ifs_sites_up=ifs_up, ifs_sites_down=ifs_down,
        ifs_sign_p=binomtest(ifs_up, ifs_up + ifs_down, 0.5, alternative="greater").pvalue
        if ifs_up + ifs_down else np.nan,
        ifs_mean_change=w.ifs.mean(), era5_mean_change=w.era5_land.mean(),
        did_mean=w.did.mean(), did_median=w.did.median(),
        did_sites_positive=int((w.did > 0).sum()), did_sites_negative=int((w.did < 0).sum()),
        did_wilcoxon_p=wilcoxon(nz, alternative="greater").pvalue if len(nz) >= 5 else np.nan,
    ))
did = pd.DataFrame(did_rows)
did.to_csv(run / "analysis_did.csv", index=False)
wide.to_csv(run / "analysis_did_per_site.csv", index=False)


# 4. Compare sites with an alarm through the first post-upgrade summer with the
# same calendar window one year earlier. We expected the upgrade's effect on
# forecast errors to be most visible as soils dried. The other end dates test
# how sensitive the comparison is to the choice of endpoint.
summer_rows = []
for end in ["2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30", "2025-10-31", "2025-11-11"]:
    stop = pd.Timestamp(end)
    for target in ("ifs", "era5_land"):
        for algorithm in ALGORITHMS:
            a = alarms[(alarms.target == target) & (alarms.algorithm == algorithm)]

            def detected(start, finish):
                return {site for site in site_ids if ((a.site == site) & a.date.between(start, finish)).any()}

            real = detected(UPGRADE, stop)
            placebo = detected(UPGRADE - pd.DateOffset(years=1), stop - pd.DateOffset(years=1))
            only_real, only_placebo = len(real - placebo), len(placebo - real)
            summer_rows.append(dict(
                window_end=end, target=target, algorithm=algorithm,
                sites_detected=len(real), sites_detected_year_earlier=len(placebo),
                only_real=only_real, only_year_earlier=only_placebo,
                exact_mcnemar_p_greater=binomtest(only_real, only_real + only_placebo, 0.5,
                                                  alternative="greater").pvalue
                if only_real + only_placebo else 1.0))
summer = pd.DataFrame(summer_rows)
summer.to_csv(run / "analysis_first_summer.csv", index=False)


# 5. Does each site's response scale with the size of its target change? Spearman
# correlation between the drop in the median IFS-ERA5-Land difference and the
# per-site difference-in-differences of the alarm rate.
from scipy.stats import spearmanr  # noqa: E402
gap = pd.read_csv(run / "target_gap_summary.csv").pivot(index="site", columns="period", values="median")
shift = (gap["before"] - gap["after"]).rename("gap_drop")  # positive: IFS drier than before
scaling = []
for algorithm in ALGORITHMS:
    w = wide[wide.algorithm == algorithm].set_index("site")
    rho = spearmanr(shift.loc[w.index], w.did)
    scaling.append(dict(algorithm=algorithm, spearman_rho=rho.correlation, p_value=rho.pvalue,
                        sites_gap_drop=int((shift > 0).sum()), sites=len(shift)))
scaling = pd.DataFrame(scaling)
scaling.to_csv(run / "analysis_response_vs_gap.csv", index=False)

# 6. Wasserstein score margin: the highest drift score each site reaches from the upgrade
# to the end of the first summer, relative to the calibrated threshold.
import json  # noqa: E402
sys.path.insert(0, str(Path.cwd()))
from experiments.plot_wasserstein_diagnostics import replay  # noqa: E402
params = json.loads((run / "ifs_params.json").read_text())["wasserstein"]
theta = float(params["threshold_drift_score"])
margin = []
for site in site_ids:
    res = pd.read_csv(run / f"ifs_{site}_residuals.csv", index_col=0, parse_dates=True)
    trace = replay(res.loc["2023-01-01":"2025-12-30", "normalized_squared_error"],
                   int(params["window_size"]), theta)
    window = trace.loc[UPGRADE:"2025-09-30"]
    margin.append(dict(site=site, max_score=window.score.max(), ratio_to_theta=window.score.max() / theta,
                       alarms=int(window.alarm.sum())))
margin = pd.DataFrame(margin)
margin.to_csv(run / "analysis_wasserstein_score_margin.csv", index=False)

# 7. Daily IFS soil moisture below its 2020-2024 minimum after the upgrade (and ERA5-Land).
minima = []
for site in site_ids:
    row = dict(site=site)
    for target in ("ifs", "era5_land"):
        observed = pd.read_csv(run / f"{target}_{site}_residuals.csv", index_col=0, parse_dates=True).observed
        floor = observed.loc[:"2024-11-11"].min()
        after = observed.loc[UPGRADE:"2025-12-30"]
        row[f"{target}_min_before"] = floor
        row[f"{target}_min_after"] = after.min()
        row[f"{target}_days_below_previous_min"] = int((after < floor).sum())
    minima.append(row)
minima = pd.DataFrame(minima)
minima.to_csv(run / "analysis_minima.csv", index=False)


def table(frame, cols, fmt=None):
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(
            (fmt.get(c, "{:.3g}").format(r[c]) if isinstance(r[c], (float, np.floating)) else str(r[c]))
            for c in cols) + " |")
    return "\n".join(out)


lines += ["\n## Upgrade detection (alarm within 42 days of 2024-11-12), vs placebo dates\n",
          table(upgrade, ["target", "algorithm", "detected_at_upgrade", "rate_at_upgrade",
                          "median_delay_days", "placebo_mean_rate", "placebo_p",
                          "autumn_placebo_mean_rate", "autumn_placebo_p"]),
          "\n## Per-site alarm-rate change (per 1,000 days) and difference-in-differences\n",
          table(did, list(did.columns)),
          "\n## First post-upgrade summer (upgrade to 30 Sep 2025) vs same window a year earlier\n",
          table(summer[summer.window_end == "2025-09-30"],
                ["target", "algorithm", "sites_detected", "sites_detected_year_earlier",
                 "only_real", "only_year_earlier", "exact_mcnemar_p_greater"]),
          "\nOther window ends (June-November 2025) are in analysis_first_summer.csv.\n",
          "\n## Per-site response vs drop in the IFS-ERA5-Land difference (Spearman)\n",
          table(scaling, list(scaling.columns)),
          f"\n## Wasserstein score margin, upgrade to 30 Sep 2025 (theta = {theta:.2f})\n",
          table(margin.sort_values("ratio_to_theta", ascending=False), list(margin.columns)),
          "\n## IFS / ERA5-Land below their 2020-2024 minimum after the upgrade\n",
          table(minima, list(minima.columns))]
pooled = pd.read_csv(run / "summary.csv")
lines += ["\n## Pooled monitoring summary\n", table(pooled, [
    "target", "algorithm", "pre_alarms", "post_alarms", "pre_rate_per_1000", "post_rate_per_1000",
    "post_rate_increase_pvalue", "episodes", "detected_episodes"])]
(run / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
