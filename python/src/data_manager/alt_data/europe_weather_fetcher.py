"""
European weather event fetcher for the weather -> energy hypothesis,
built on the same free Open-Meteo historical archive API as
weather_fetcher.py (ERA5 reanalysis, no key, one request covers years of
daily data per location) -- a SEPARATE module rather than extending the
existing one, matching this repo's "one file per source" convention
(weather_fetcher.py/disaster_fetcher.py/geopolitical_fetcher.py are all
separate despite sharing a shape) since this covers a different
geography for a different hypothesis (CrudeOIL's Gulf/Permian exposure
vs. European electricity's weather sensitivity).

WHY THREE VARIABLES, NOT JUST TEMPERATURE -- per the user's own framing:
  Temperature -> electricity demand (heating/cooling)
  Wind        -> wind generation (a large and growing share of Irish/UK/
                 German electricity)
  Cloud/sun   -> solar generation
The single most interesting compound case the user described explicitly
("cold + calm" -- heating demand up AND wind generation down at once) is
NOT visible from any one variable alone, so every event row carries all
three anomaly values regardless of which one (if any) triggered the
event -- pattern_scanner.py can filter on any combination, including
compound ones, once this is wired in.

WHY Z-SCORE, NOT A FIXED DEGREES-C THRESHOLD -- per the user's own ask
("Expected wind generation is 22% above the seasonal norm" /
"temperatures are 3.5C above the historical norm", i.e. "how UNUSUAL",
not just "what's the raw value"). Temperature, wind speed and solar
radiation are different units on different natural scales, so a single
threshold in "degrees" doesn't generalize -- each variable's anomaly is
standardized against ITS OWN climatological standard deviation (same
windowed-pooled-across-years normal weather_fetcher.py already uses),
giving one comparable "how many standard deviations from normal" number
per variable, matching the "+2.8 standard deviations" framing directly.

REGIONS -- deliberately small on this first pass (same "start narrow"
reasoning as every other source in this pipeline): one demand+some-wind
point for Ireland, one demand point for GB, one wind-heavy point for GB
(East coast, near North Sea offshore wind), one demand+wind point for
Germany (North Sea coast, Germany's own wind-heavy region) -- matching
the existing 4-region convention.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from openmeteo_client import get_with_retry

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# name -> (lat, lon, why it matters for European electricity)
REGIONS = {
    "Dublin_IE":   (53.3498, -6.2603, "Ireland demand centre + Irish Sea/west-coast wind exposure"),
    "London_UK":   (51.5074, -0.1278, "GB demand centre"),
    "Hull_UK":     (53.7676, -0.3274, "GB East coast, North Sea offshore wind exposure"),
    "Hamburg_DE":  (53.5511, 9.9937, "Germany North Sea coast, demand + wind exposure"),
}

DAILY_VARS = "temperature_2m_max,temperature_2m_min,windspeed_10m_max,shortwave_radiation_sum,precipitation_sum"
DEFAULT_START = "2016-01-01"       # matches GOLD's coverage in commodity_prices.py, same convention as weather_fetcher.py
ANOMALY_WINDOW_DAYS = 15           # +/- days around the same calendar day, pooled across years, for the "normal"
ZSCORE_THRESHOLD = 2.0             # how many standard deviations from normal counts as an "event"


def fetch_region_history(region, start_date=None, end_date=None):
    lat, lon, _why = REGIONS[region]
    start_date = start_date or DEFAULT_START
    end_date = end_date or pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start_date, "end_date": end_date,
        "daily": DAILY_VARS,
        "timezone": "UTC",
    }
    resp = get_with_retry(ARCHIVE_URL, params, timeout=60)
    daily = resp.json()["daily"]
    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["time"])
    df["region"] = region
    return df.drop(columns=["time"])


def _windowed_normal_and_std(g, value_col):
    """Same-calendar-day climatological mean AND std (+/- ANOMALY_WINDOW_
    DAYS, pooled across every year in the fetched history), per region --
    generalizes weather_fetcher.py's _add_anomaly to also return std so a
    z-score can be computed, not just a raw delta."""
    normals, stds = [], []
    for doy in g["day_of_year"]:
        lo, hi = (doy - ANOMALY_WINDOW_DAYS) % 366, (doy + ANOMALY_WINDOW_DAYS) % 366
        mask = g["day_of_year"].between(lo, hi) if lo <= hi else ((g["day_of_year"] >= lo) | (g["day_of_year"] <= hi))
        window_vals = g.loc[mask, value_col]
        normals.append(window_vals.mean())
        stds.append(window_vals.std())
    return normals, stds


def _add_anomalies(df):
    df = df.sort_values("date").copy()
    df["day_of_year"] = df["date"].dt.dayofyear
    out = []
    for region, g in df.groupby("region"):
        g = g.reset_index(drop=True)
        for col, prefix in (
            ("temperature_2m_max", "temp"),
            ("windspeed_10m_max", "wind"),
            ("shortwave_radiation_sum", "solar"),
        ):
            normal, std = _windowed_normal_and_std(g, col)
            g[f"{prefix}_normal"] = normal
            g[f"{prefix}_std"] = std
            g[f"{prefix}_anomaly"] = g[col] - g[f"{prefix}_normal"]
            g[f"{prefix}_zscore"] = g[f"{prefix}_anomaly"] / g[f"{prefix}_std"].replace(0, np.nan)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def fetch_and_update(csv_path, start_date=None, end_date=None):
    """Full re-fetch + re-derive per run, same reasoning as
    weather_fetcher.py: every day's z-score depends on the whole
    history's climatological normal/std, so partial appends would need
    to recompute past anomalies anyway. Cheap: 4 regions x 1 request
    each, even for a decade of daily data."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    for region in REGIONS:
        print(f"    [i] Fetching {region} ({REGIONS[region][2]})...")
        frames.append(fetch_region_history(region, start_date, end_date))
    all_regions = pd.concat(frames, ignore_index=True)
    with_anomaly = _add_anomalies(all_regions)

    max_abs_z = with_anomaly[["temp_zscore", "wind_zscore", "solar_zscore"]].abs().max(axis=1)
    events = with_anomaly[max_abs_z >= ZSCORE_THRESHOLD].copy()
    events["event_id"] = events["region"] + "_" + events["date"].dt.strftime("%Y%m%d")

    def _label(row):
        parts = []
        if abs(row["temp_zscore"]) >= ZSCORE_THRESHOLD:
            parts.append("unusually_hot" if row["temp_zscore"] > 0 else "unusually_cold")
        if abs(row["wind_zscore"]) >= ZSCORE_THRESHOLD:
            parts.append("unusually_windy" if row["wind_zscore"] > 0 else "unusually_calm")
        if abs(row["solar_zscore"]) >= ZSCORE_THRESHOLD:
            parts.append("unusually_sunny" if row["solar_zscore"] > 0 else "unusually_dull")
        return "+".join(parts) if parts else "borderline"

    events["direction"] = events.apply(_label, axis=1)
    # Flags the compound case the user specifically called out -- cold AND calm at once,
    # regardless of whether either alone cleared the z-score threshold on its own.
    events["is_cold_and_calm"] = (events["temp_zscore"] <= -1.0) & (events["wind_zscore"] <= -1.0)

    events = events.rename(columns={"date": "timestamp"})
    events["source"] = "openmeteo_europe_weather_anomaly"
    keep = [
        "event_id", "timestamp", "region", "direction", "is_cold_and_calm",
        "temperature_2m_max", "temp_normal", "temp_zscore",
        "windspeed_10m_max", "wind_normal", "wind_zscore",
        "shortwave_radiation_sum", "solar_normal", "solar_zscore",
        "precipitation_sum", "source",
    ]
    events = events[keep].sort_values("timestamp")
    events.to_csv(csv_path, index=False)

    print(f"    [OK] Europe weather: {len(events)} anomaly day(s) (>= {ZSCORE_THRESHOLD} std dev on any of "
          f"temp/wind/solar) across {len(REGIONS)} region(s), {start_date or DEFAULT_START} -> {end_date or 'today'} "
          f"-> {csv_path.name}")
    print(f"    [i]  {int(events['is_cold_and_calm'].sum())} of those are the compound 'cold + calm' case specifically.")
    return len(events)


SUSTAINED_ROLLING_DAYS = 5    # "about a working week" -- long enough to matter for gas storage/
                               # sustained demand, short enough to still leave a reasonable event count
SUSTAINED_ZSCORE_THRESHOLD = 1.0  # lower than the single-day 2.0 -- a 5-day ROLLING MEAN clearing
                                    # 1.0 std dev is already a meaningfully persistent condition;
                                    # requiring 2.0 on an already-smoothed mean would be too strict


def _collapse_to_spells(df, zcol, threshold, sign):
    """Consecutive days where sign*zcol >= threshold collapse to ONE row per
    spell, at the spell's START date -- same "don't let repeated readings of
    the same underlying event inflate the sample" reasoning as
    event_price_correlator.py's hurricane-peak collapse, applied here to
    rolling-window trigger days instead of 6-hourly storm track points. The
    START date (not peak or end) is used specifically because that's the
    earliest point a real trading decision could actually be made -- you
    can't know in advance a spell will keep going, only that it started."""
    d = df.sort_values("date").reset_index(drop=True)
    active = (d[zcol] * sign) >= threshold
    spell_id = (active != active.shift(fill_value=False)).cumsum()
    d = d.assign(_spell_id=spell_id, _active=active)
    active_rows = d[d["_active"]]
    if active_rows.empty:
        return active_rows.copy()
    spells = active_rows.groupby("_spell_id").first().reset_index(drop=True)
    spells["spell_length_days"] = active_rows.groupby("_spell_id").size().values
    return spells


def fetch_and_update_sustained(csv_path, rolling_days=SUSTAINED_ROLLING_DAYS,
                                zscore_threshold=SUSTAINED_ZSCORE_THRESHOLD,
                                start_date=None, end_date=None):
    """Sustained/cumulative anomaly events: a ROLLING N-day mean z-score
    clearing a threshold, collapsed to one row per continuous spell --
    physically better-motivated than a single anomalous day for energy
    fundamentals (a single cold Tuesday barely registers; a genuinely cold
    WEEK strains gas storage and sustains elevated demand). Reuses the same
    per-day z-score computation as fetch_and_update, just rolled and
    collapsed to spells before thresholding. Same two-stage convention as
    the rest of this pipeline (weather_fetcher.py's own fixed 8C/12C
    thresholds): this fetcher applies one reasonably generous threshold to
    produce a real, eyeball-able CSV; pattern_scanner.py sweeps stricter
    sub-thresholds within it."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    for region in REGIONS:
        print(f"    [i] Fetching {region} ({REGIONS[region][2]})...")
        frames.append(fetch_region_history(region, start_date, end_date))
    all_regions = pd.concat(frames, ignore_index=True)
    with_anomaly = _add_anomalies(all_regions)

    rolled = []
    for region, g in with_anomaly.groupby("region"):
        g = g.sort_values("date").reset_index(drop=True)
        for col, prefix in (("temp_zscore", "temp"), ("wind_zscore", "wind"), ("solar_zscore", "solar")):
            g[f"{prefix}_roll_z"] = g[col].rolling(rolling_days, min_periods=rolling_days).mean()
        rolled.append(g)
    full = pd.concat(rolled, ignore_index=True)

    spell_frames = []
    for prefix, extreme_dir, sign in (
        ("temp", "sustained_hot", 1), ("temp", "sustained_cold", -1),
        ("wind", "sustained_windy", 1), ("wind", "sustained_calm", -1),
        ("solar", "sustained_sunny", 1), ("solar", "sustained_dull", -1),
    ):
        for region, g in full.groupby("region"):
            spells = _collapse_to_spells(g, f"{prefix}_roll_z", zscore_threshold, sign)
            if spells.empty:
                continue
            spells = spells.copy()
            spells["direction"] = extreme_dir
            spell_frames.append(spells)

    events = pd.concat(spell_frames, ignore_index=True) if spell_frames else full.iloc[0:0].assign(direction=None, spell_length_days=None)
    if not events.empty:
        events["is_sustained_cold_and_calm"] = (events["temp_roll_z"] <= -0.75) & (events["wind_roll_z"] <= -0.75)
        events["event_id"] = (events["region"] + "_" + events["date"].dt.strftime("%Y%m%d") + "_" + events["direction"])
        events = events.rename(columns={"date": "timestamp"})
        events["source"] = "openmeteo_europe_weather_sustained"
        keep = ["event_id", "timestamp", "region", "direction", "spell_length_days", "is_sustained_cold_and_calm",
                "temp_roll_z", "wind_roll_z", "solar_roll_z", "source"]
        events = events[keep].sort_values("timestamp")
    events.to_csv(csv_path, index=False)

    print(f"    [OK] Europe SUSTAINED weather: {len(events)} spell(s) ({rolling_days}-day rolling mean "
          f">= {zscore_threshold} std dev, collapsed to one row per continuous spell) across {len(REGIONS)} "
          f"region(s), {start_date or DEFAULT_START} -> {end_date or 'today'} -> {csv_path.name}")
    if len(events):
        print(f"    [i]  {int(events['is_sustained_cold_and_calm'].sum())} of those are the compound "
              f"sustained 'cold + calm' case; median spell length {events['spell_length_days'].median():.0f} days.")
    return len(events)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--sustained", action="store_true", help="Run the sustained/cumulative variant instead of the single-day one.")
    args = parser.parse_args()

    data_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data"
    if args.sustained:
        fetch_and_update_sustained(data_dir / "europe_weather_sustained_events.csv", start_date=args.start, end_date=args.end)
    else:
        fetch_and_update(data_dir / "europe_weather_events.csv", start_date=args.start, end_date=args.end)
