"""
Scans every alt-data source for candidate event-based trading signals and
ranks them, so "the 5 strongest patterns" is an evidence-based selection
rather than eyeballing the spreadsheets and picking whatever looks
striking (the March 2026 conflict spike is a great STORY but it's one
data point -- a real selection process needs a sample-size floor and a
significance measure, not just the single best-looking mean).

For every candidate (a filter on one event source + a forward window +
a commodity), computes:
  n            -- sample size (candidates below MIN_SAMPLE are dropped
                  outright, before ranking, regardless of how good their
                  mean looks -- a 3-event "pattern" is a story, not a signal)
  mean_pct     -- average forward price move
  win_rate     -- % of occurrences where the move matched the mean's sign
  t_stat       -- mean / (std / sqrt(n)), a standard "is this consistent
                  enough relative to its own noise, not just its sample
                  size" measure -- the primary ranking key, not raw mean_pct,
                  specifically so a huge move on a tiny/noisy sample doesn't
                  outrank a smaller, steadier edge on a bigger sample.

This is a SCREENING step, not a backtest -- it identifies candidates,
event_pattern_backtest.py turns the survivors into an actual trade
simulation with costs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"
MIN_SAMPLE = 15
WINDOWS = (1, 3, 5)
COMMODITIES = ("GOLD", "CRUDEOIL")
# European weather->energy candidates (see europe_weather_fetcher.py / commodity_prices.py headers
# for why these specific instruments). Kept SEPARATE from COMMODITIES/scan_weather's existing
# GOLD/CRUDEOIL scope rather than merged in, so scan_european_weather_energy() below can be run (and
# its baseline computed) independently -- GOLD/CRUDEOIL are still included as a genuine "should show
# nothing" control, same reasoning weather_fetcher.py's own GOLD column already documents.
EUROPE_ENERGY_COMMODITIES = ("GOLD", "CRUDEOIL", "ENEL_IT", "RWE_DE", "ENGIE_FR", "ENI_IT", "BP_UK", "EUROPE_50", "FRANCE_40")
# Geopolitical-shape extension (2026-08-17): the ONE proven pattern (conflict volume -> CrudeOIL)
# extended to instruments with a plausible DIRECT economic link to conflict -- safe-haven FX,
# European defense contractors, freight/logistics -- rather than assumed to generalize. GOLD/
# CRUDEOIL kept in for direct comparison against the already-validated result.
GEOPOLITICAL_EXTENDED_INSTRUMENTS = ("GOLD", "CRUDEOIL", "USDCHF", "USDJPY", "BAE_SYSTEMS", "RHEINMETALL_DE", "EXPEDITORS")


def _baseline_moves():
    """UNCONDITIONAL forward move stats -- what GOLD/CrudeOIL did over the
    same kind of window on an ARBITRARY day, no event required. Without
    this, a pattern that's "positive" could just be riding a multi-year
    bull market rather than reacting to the event at all (GOLD roughly
    doubled 2016-2025) -- every candidate below is judged against this,
    not against zero, specifically to catch that."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from commodity_prices import load_all as load_all_commodity_prices
    prices = load_all_commodity_prices()
    baseline = {}
    for name, df in prices.items():
        closes = df["close"]
        for w in WINDOWS:
            pct = (closes.shift(-w) - closes) / closes * 100
            baseline[(name, w)] = {"mean_pct": pct.mean(), "std_pct": pct.std()}
    return baseline


BASELINE = _baseline_moves()


def _score(moves):
    moves = moves.dropna()
    n = len(moves)
    if n < MIN_SAMPLE:
        return None
    mean = moves.mean()
    std = moves.std(ddof=1)
    if std == 0 or np.isnan(std):
        return None
    t_stat = mean / (std / np.sqrt(n))
    win_rate = (np.sign(moves) == np.sign(mean)).mean() if mean != 0 else np.nan
    return {"n": n, "mean_pct": round(mean, 3), "median_pct": round(moves.median(), 3),
            "win_rate": round(win_rate, 3), "std_pct": round(std, 3), "t_stat": round(t_stat, 2)}


def _evaluate(label, subset, commodity, window):
    col = f"{commodity}_move_{window}d_pct"
    if col not in subset.columns:
        return None
    stats = _score(subset[col])
    if stats is None:
        return None
    base = BASELINE[(commodity, window)]
    excess_mean = stats["mean_pct"] - round(base["mean_pct"], 3)
    # Excess t-stat: is the candidate's mean distinguishable from the
    # UNCONDITIONAL baseline mean (not from zero) relative to the
    # candidate's own noise -- this is the number that actually answers
    # "does this event add anything beyond what the asset does anyway."
    excess_t = (stats["mean_pct"] - base["mean_pct"]) / (stats["std_pct"] / np.sqrt(stats["n"])) if stats["std_pct"] else np.nan
    return {"pattern": label, "commodity": commodity, "window_days": window, **stats,
            "baseline_mean_pct": round(base["mean_pct"], 3),
            "excess_mean_pct": round(excess_mean, 3),
            "excess_t_stat": round(excess_t, 2)}


def scan_disasters():
    df = pd.read_csv(DATA_DIR / "disasters_vs_price.csv", parse_dates=["timestamp"])
    quakes = df[df["source"] == "usgs_earthquake"]
    storms = df[df["source"] == "noaa_hurricane"]

    candidates = []
    for mag_floor in (6.0, 6.5, 7.0):
        sub = quakes[quakes["magnitude"] >= mag_floor]
        candidates.append((f"Earthquake M>={mag_floor}", sub))
    for cat_floor in (1, 2, 3, 4):
        sub = storms[storms["category"] >= cat_floor]
        candidates.append((f"Hurricane (peak) category>={cat_floor}", sub))

    results = []
    for label, sub in candidates:
        for commodity in COMMODITIES:
            for window in WINDOWS:
                r = _evaluate(label, sub, commodity, window)
                if r:
                    results.append(r)
    return results


def scan_weather():
    df = pd.read_csv(DATA_DIR / "weather_vs_price.csv", parse_dates=["timestamp"])

    candidates = []
    for direction in ("unusually_cold", "unusually_hot"):
        for region in list(df["region"].unique()) + [None]:  # None = all regions pooled
            for thresh in (8.0, 12.0):
                sub = df[(df["direction"] == direction) & (df["temp_anomaly_c"].abs() >= thresh)]
                if region is not None:
                    sub = sub[sub["region"] == region]
                    label = f"{direction} >={thresh}C @ {region}"
                else:
                    label = f"{direction} >={thresh}C @ any Gulf/Permian region"
                candidates.append((label, sub))

    results = []
    for label, sub in candidates:
        for commodity in COMMODITIES:
            for window in WINDOWS:
                r = _evaluate(label, sub, commodity, window)
                if r:
                    results.append(r)
    return results


def scan_european_weather_energy():
    """European weather -> energy hypothesis, Phase 1 of the "weather
    market radar" idea. Sweeps single-variable z-score extremes (temp/
    wind/solar, each direction, each region, three thresholds) AND the
    compound "cold + calm" case the user specifically called out as the
    most theoretically interesting (heating demand up AND wind
    generation down at once) -- pre-computed as is_cold_and_calm in
    europe_weather_fetcher.py rather than re-derived here. Candidates
    are evaluated against EUROPE_ENERGY_COMMODITIES (the 7 new
    utility/index candidates, plus GOLD/CRUDEOIL kept as the same
    "should show nothing" control this project always uses)."""
    df = pd.read_csv(DATA_DIR / "europe_weather_vs_price.csv", parse_dates=["timestamp"])
    regions = list(df["region"].unique()) + [None]  # None = all regions pooled

    candidates = []
    for var, col in (("temp", "temp_zscore"), ("wind", "wind_zscore"), ("solar", "solar_zscore")):
        for extreme_dir, sign in (("high", 1), ("low", -1)):
            for region in regions:
                for thresh in (2.0, 2.5, 3.0):
                    sub = df[(df[col] * sign) >= thresh]
                    if region is not None:
                        sub = sub[sub["region"] == region]
                        label = f"{var} {extreme_dir} z>={thresh} @ {region}"
                    else:
                        label = f"{var} {extreme_dir} z>={thresh} @ any region"
                    candidates.append((label, sub))

    for region in regions:
        sub = df[df["is_cold_and_calm"] == True]  # noqa: E712 -- explicit bool compare reads clearer here
        if region is not None:
            sub = sub[sub["region"] == region]
            label = f"COMPOUND cold+calm @ {region}"
        else:
            label = "COMPOUND cold+calm @ any region"
        candidates.append((label, sub))

    results = []
    for label, sub in candidates:
        for commodity in EUROPE_ENERGY_COMMODITIES:
            for window in WINDOWS:
                r = _evaluate(label, sub, commodity, window)
                if r:
                    results.append(r)
    return results


def scan_european_weather_energy_sustained():
    """Sustained/cumulative variant of scan_european_weather_energy(): the
    trigger is a multi-day (5-day rolling mean) anomaly SPELL, already
    collapsed to one row per continuous spell by
    europe_weather_fetcher.fetch_and_update_sustained() (so this doesn't
    need its own overlap-collapse logic, unlike the daily-anomaly version's
    raw z-score sweep). Sweeps stricter sub-thresholds on the already-
    generous fetcher-level 1.0 std dev floor, same two-stage convention as
    every other scan_*() here."""
    df = pd.read_csv(DATA_DIR / "europe_weather_sustained_vs_price.csv", parse_dates=["timestamp"])
    regions = list(df["region"].unique()) + [None]

    candidates = []
    for direction in ("sustained_hot", "sustained_cold", "sustained_windy", "sustained_calm", "sustained_sunny", "sustained_dull"):
        for region in regions:
            for min_spell_len in (1, 3, 5):
                sub = df[(df["direction"] == direction) & (df["spell_length_days"] >= min_spell_len)]
                if region is not None:
                    sub = sub[sub["region"] == region]
                    label = f"{direction} (spell>={min_spell_len}d) @ {region}"
                else:
                    label = f"{direction} (spell>={min_spell_len}d) @ any region"
                candidates.append((label, sub))

    for region in regions:
        for min_spell_len in (1, 3, 5):
            sub = df[(df["is_sustained_cold_and_calm"] == True) & (df["spell_length_days"] >= min_spell_len)]  # noqa: E712
            if region is not None:
                sub = sub[sub["region"] == region]
                label = f"SUSTAINED COMPOUND cold+calm (spell>={min_spell_len}d) @ {region}"
            else:
                label = f"SUSTAINED COMPOUND cold+calm (spell>={min_spell_len}d) @ any region"
            candidates.append((label, sub))

    results = []
    for label, sub in candidates:
        for commodity in EUROPE_ENERGY_COMMODITIES:
            for window in WINDOWS:
                r = _evaluate(label, sub, commodity, window)
                if r:
                    results.append(r)
    return results


def scan_european_weather_forecast_surprise():
    """The genuinely-actionable version of the weather->energy hypothesis:
    reacts to a FORECAST REVISION (the 1-day-out view vs. the 5-day-out
    view for the same target date), timestamped to when that revision was
    actually knowable -- not to realized weather after the fact. See
    europe_weather_forecast_surprise_fetcher.py's module docstring for the
    full reasoning. Same sweep shape as scan_european_weather_energy()."""
    df = pd.read_csv(DATA_DIR / "europe_weather_forecast_surprise_vs_price.csv", parse_dates=["timestamp"])
    regions = list(df["region"].unique()) + [None]

    candidates = []
    for var, col in (("temp", "temp_revision_zscore"), ("wind", "wind_revision_zscore"), ("solar", "solar_revision_zscore")):
        for extreme_dir, sign in (("turned_higher", 1), ("turned_lower", -1)):
            for region in regions:
                for thresh in (2.0, 2.5, 3.0):
                    sub = df[(df[col] * sign) >= thresh]
                    if region is not None:
                        sub = sub[sub["region"] == region]
                        label = f"{var} forecast {extreme_dir} z>={thresh} @ {region}"
                    else:
                        label = f"{var} forecast {extreme_dir} z>={thresh} @ any region"
                    candidates.append((label, sub))

    for region in regions:
        sub = df[df["is_surprise_colder_and_calmer"] == True]  # noqa: E712
        if region is not None:
            sub = sub[sub["region"] == region]
            label = f"FORECAST-SURPRISE COMPOUND colder+calmer @ {region}"
        else:
            label = "FORECAST-SURPRISE COMPOUND colder+calmer @ any region"
        candidates.append((label, sub))

    results = []
    for label, sub in candidates:
        for commodity in EUROPE_ENERGY_COMMODITIES:
            for window in WINDOWS:
                r = _evaluate(label, sub, commodity, window)
                if r:
                    results.append(r)
    return results


def scan_geopolitical_daily():
    df = pd.read_csv(DATA_DIR / "geopolitical_daily_vs_price.csv", parse_dates=["timestamp"])

    candidates = []
    for pct in (0.75, 0.85, 0.90, 0.95):
        floor = df["conflict_event_count"].quantile(pct)
        sub = df[df["conflict_event_count"] >= floor]
        candidates.append((f"Conflict event count >= p{int(pct*100)} ({floor:.0f} events/day)", sub))
    for gmin in (-10.0, -8.0):
        sub = df[df["goldstein_min"] <= gmin]
        candidates.append((f"Goldstein min <= {gmin}", sub))
    # Combined: both severe AND high-volume the same day
    combo = df[(df["goldstein_min"] <= -10.0) & (df["conflict_event_count"] >= df["conflict_event_count"].median())]
    candidates.append(("Goldstein min <= -10 AND event count >= median", combo))

    results = []
    for label, sub in candidates:
        for commodity in COMMODITIES:
            for window in WINDOWS:
                r = _evaluate(label, sub, commodity, window)
                if r:
                    results.append(r)
    return results


def scan_geopolitical_extended():
    """Same GDELT conflict-daily source and trigger shapes as
    scan_geopolitical_daily(), evaluated against GEOPOLITICAL_EXTENDED_
    INSTRUMENTS instead of just GOLD/CRUDEOIL -- does the ONE proven
    pattern (conflict volume/severity -> a commodity move) generalize to
    instruments with a more DIRECT economic link to conflict than gold/oil
    (safe-haven currencies, defense contractors, freight/logistics)? Kept
    as a separate function (not merged into scan_geopolitical_daily) so
    its own candidate list stays independently auditable, same convention
    as scan_european_weather_energy() vs. scan_weather()."""
    df = pd.read_csv(DATA_DIR / "geopolitical_daily_vs_price.csv", parse_dates=["timestamp"])

    candidates = []
    for pct in (0.75, 0.85, 0.90, 0.95):
        floor = df["conflict_event_count"].quantile(pct)
        sub = df[df["conflict_event_count"] >= floor]
        candidates.append((f"Conflict event count >= p{int(pct*100)} ({floor:.0f} events/day)", sub))
    for gmin in (-10.0, -8.0):
        sub = df[df["goldstein_min"] <= gmin]
        candidates.append((f"Goldstein min <= {gmin}", sub))
    combo = df[(df["goldstein_min"] <= -10.0) & (df["conflict_event_count"] >= df["conflict_event_count"].median())]
    candidates.append(("Goldstein min <= -10 AND event count >= median", combo))

    results = []
    for label, sub in candidates:
        for commodity in GEOPOLITICAL_EXTENDED_INSTRUMENTS:
            for window in WINDOWS:
                r = _evaluate(label, sub, commodity, window)
                if r:
                    results.append(r)
    return results


CENTRAL_BANK_INSTRUMENTS = ("GOLD", "CRUDEOIL", "USDCHF", "USDJPY", "EURUSD", "EUROPE_50", "FRANCE_40")


def scan_central_bank_rate_moves():
    """Central bank rate-decision catalyst (2026-08-17, see central_bank_
    rate_fetcher.py for why this is a magnitude-of-CHANGE scan rather than
    the originally-intended forecast-surprise version -- no free historical
    consensus-forecast source was found). Sweeps direction (hike/cut) x
    currency x a magnitude floor -- a 0.25pt move is the standard single
    "notch," so 0.25/0.50/0.75 covers "any decision" through "a big/
    surprise-sized one" without needing an actual forecast to compare
    against."""
    df = pd.read_csv(DATA_DIR / "central_bank_rate_vs_price.csv", parse_dates=["timestamp"])
    currencies = list(df["currency"].unique()) + [None]

    candidates = []
    for direction in ("hike", "cut"):
        for currency in currencies:
            for mag_floor in (0.25, 0.50, 0.75):
                sub = df[(df["direction"] == direction) & (df["rate_change_pct"].abs() >= mag_floor)]
                if currency is not None:
                    sub = sub[sub["currency"] == currency]
                    label = f"{direction} >={mag_floor}pt @ {currency}"
                else:
                    label = f"{direction} >={mag_floor}pt @ any currency"
                candidates.append((label, sub))

    results = []
    for label, sub in candidates:
        for commodity in CENTRAL_BANK_INSTRUMENTS:
            for window in WINDOWS:
                r = _evaluate(label, sub, commodity, window)
                if r:
                    results.append(r)
    return results


def main():
    all_results = (scan_disasters() + scan_weather() + scan_geopolitical_daily()
                   + scan_european_weather_energy() + scan_european_weather_energy_sustained()
                   + scan_european_weather_forecast_surprise() + scan_geopolitical_extended()
                   + scan_central_bank_rate_moves())
    ranked = pd.DataFrame(all_results)
    ranked["abs_excess_t"] = ranked["excess_t_stat"].abs()
    ranked = ranked.sort_values("abs_excess_t", ascending=False).drop(columns=["abs_excess_t"])

    out_path = DATA_DIR / "pattern_scan_ranked.csv"
    ranked.to_csv(out_path, index=False)
    print(f"[✔] {len(ranked)} candidate(s) scanned (min sample size {MIN_SAMPLE}), ranked by |excess t-stat vs. the asset's own unconditional baseline| -> {out_path}")
    print()
    cols = ["pattern", "commodity", "window_days", "n", "mean_pct", "baseline_mean_pct",
            "excess_mean_pct", "win_rate", "excess_t_stat"]
    print(ranked[cols].head(30).to_string(index=False))
    return ranked


if __name__ == "__main__":
    main()
