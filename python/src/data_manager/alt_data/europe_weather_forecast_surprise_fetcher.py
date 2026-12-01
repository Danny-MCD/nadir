"""
Forecast-SURPRISE fetcher for the weather->energy hypothesis -- the
genuinely correct version of the user's original idea ("ECMWF has
shifted its forecast dramatically colder, but the market hasn't moved
yet"), as distinct from europe_weather_fetcher.py's REALIZED-weather
tests. Uses Open-Meteo's free Previous Runs API
(https://open-meteo.com/en/docs/previous-runs-api), which archives what
a model forecast for a given day AT DIFFERENT LEAD TIMES -- confirmed
via live queries, not assumed:
  - Endpoint: https://previous-runs-api.open-meteo.com/v1/forecast
  - Supports real start_date/end_date historical ranges (not just a
    rolling recent window).
  - Real (non-null) forecast data starts ~April 2024, NOT January 2024 as
    early documentation suggested -- verified empirically by probing
    several dates before committing to a start date. This gives ~2.3
    years of history, meaningfully shorter than the 10-year window the
    realized-weather tests used -- expect materially smaller sample
    sizes, stated up front rather than discovered as a surprise later.
  - Variables use an hourly-only "_previous_dayN" suffix (the daily-
    aggregate endpoint rejects this suffix outright, confirmed via a
    real 400 error before switching to hourly+manual resample) --
    temperature_2m, wind_speed_10m, shortwave_radiation confirmed
    working with _previous_day1/_previous_day5 suffixes.

THE KEY METRIC: for a given TARGET date, `revision = previous_day1_value
- previous_day5_value` -- how much the near-term (1-day-out) forecast
differs from what was expected 5 days earlier, for the SAME day. This
is available the moment the previous_day1 forecast is ISSUED, i.e. 1
DAY BEFORE the target date -- so every event's timestamp here is shifted
back by 1 day from the target date, deliberately, to reflect when a real
trader could actually have known this and acted, rather than when the
weather itself happened. This is the whole point of testing forecast
SURPRISE rather than realized weather: it's actionable in advance.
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

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

REGIONS = {
    "Dublin_IE":  (53.3498, -6.2603, "Ireland demand centre + Irish Sea/west-coast wind exposure"),
    "London_UK":  (51.5074, -0.1278, "GB demand centre"),
    "Hull_UK":    (53.7676, -0.3274, "GB East coast, North Sea offshore wind exposure"),
    "Hamburg_DE": (53.5511, 9.9937, "Germany North Sea coast, demand + wind exposure"),
}

# Empirically confirmed coverage start (see module docstring) -- probed 2021 through 2024 before
# finding this; do not move this earlier without re-verifying, the field returns null before this.
DEFAULT_START = "2024-04-01"
NEAR_LEAD_DAYS = 1     # the forecast horizon treated as "current view"
FAR_LEAD_DAYS = 5      # the forecast horizon treated as "the earlier view we're comparing against"
ZSCORE_THRESHOLD = 2.0


def fetch_region_revisions(region, start_date=None, end_date=None):
    lat, lon, _why = REGIONS[region]
    start_date = start_date or DEFAULT_START
    end_date = end_date or pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    hourly_vars = []
    for base in ("temperature_2m", "wind_speed_10m", "shortwave_radiation"):
        hourly_vars += [base, f"{base}_previous_day{NEAR_LEAD_DAYS}", f"{base}_previous_day{FAR_LEAD_DAYS}"]
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start_date, "end_date": end_date,
        "hourly": ",".join(hourly_vars),
        "timezone": "UTC",
    }
    resp = get_with_retry(PREVIOUS_RUNS_URL, params, timeout=180)
    hourly = resp.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.normalize()

    daily = df.groupby("date").agg(
        temp_actual_max=("temperature_2m", "max"),
        temp_near_max=(f"temperature_2m_previous_day{NEAR_LEAD_DAYS}", "max"),
        temp_far_max=(f"temperature_2m_previous_day{FAR_LEAD_DAYS}", "max"),
        wind_actual_max=("wind_speed_10m", "max"),
        wind_near_max=(f"wind_speed_10m_previous_day{NEAR_LEAD_DAYS}", "max"),
        wind_far_max=(f"wind_speed_10m_previous_day{FAR_LEAD_DAYS}", "max"),
        solar_actual_sum=("shortwave_radiation", "sum"),
        solar_near_sum=(f"shortwave_radiation_previous_day{NEAR_LEAD_DAYS}", "sum"),
        solar_far_sum=(f"shortwave_radiation_previous_day{FAR_LEAD_DAYS}", "sum"),
    ).reset_index()
    daily["region"] = region
    return daily


def fetch_and_update(csv_path, start_date=None, end_date=None):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    for region in REGIONS:
        print(f"    [i] Fetching {region} forecast-revision history ({REGIONS[region][2]})...")
        frames.append(fetch_region_revisions(region, start_date, end_date))
    all_regions = pd.concat(frames, ignore_index=True)

    for prefix in ("temp", "wind", "solar"):
        near_col = f"{prefix}_near_max" if prefix != "solar" else f"{prefix}_near_sum"
        far_col = f"{prefix}_far_max" if prefix != "solar" else f"{prefix}_far_sum"
        all_regions[f"{prefix}_revision"] = all_regions[near_col] - all_regions[far_col]

    out = []
    for region, g in all_regions.groupby("region"):
        g = g.copy()
        for prefix in ("temp", "wind", "solar"):
            std = g[f"{prefix}_revision"].std()
            g[f"{prefix}_revision_zscore"] = g[f"{prefix}_revision"] / std if std else np.nan
        out.append(g)
    all_regions = pd.concat(out, ignore_index=True)

    max_abs_z = all_regions[["temp_revision_zscore", "wind_revision_zscore", "solar_revision_zscore"]].abs().max(axis=1)
    events = all_regions[max_abs_z >= ZSCORE_THRESHOLD].copy()
    events = events.dropna(subset=["temp_revision_zscore", "wind_revision_zscore", "solar_revision_zscore"], how="all")

    def _label(row):
        parts = []
        if abs(row["temp_revision_zscore"]) >= ZSCORE_THRESHOLD:
            parts.append("forecast_turned_hotter" if row["temp_revision_zscore"] > 0 else "forecast_turned_colder")
        if abs(row["wind_revision_zscore"]) >= ZSCORE_THRESHOLD:
            parts.append("forecast_turned_windier" if row["wind_revision_zscore"] > 0 else "forecast_turned_calmer")
        if abs(row["solar_revision_zscore"]) >= ZSCORE_THRESHOLD:
            parts.append("forecast_turned_sunnier" if row["solar_revision_zscore"] > 0 else "forecast_turned_duller")
        return "+".join(parts) if parts else "borderline"

    events["direction"] = events.apply(_label, axis=1)
    events["is_surprise_colder_and_calmer"] = (events["temp_revision_zscore"] <= -1.0) & (events["wind_revision_zscore"] <= -1.0)

    # THE KEY SHIFT: timestamp = target date MINUS NEAR_LEAD_DAYS -- when the previous_day1
    # forecast was actually issued/knowable, not when the target-date weather happened. See
    # module docstring for why this matters (this is what makes it a genuinely actionable,
    # ahead-of-the-event signal rather than a repeat of the realized-weather test).
    events["event_id"] = events["region"] + "_" + events["date"].dt.strftime("%Y%m%d") + "_fcrev"
    events["timestamp"] = events["date"] - pd.Timedelta(days=NEAR_LEAD_DAYS)
    events["target_date"] = events["date"]
    events["source"] = "openmeteo_forecast_surprise"

    keep = ["event_id", "timestamp", "target_date", "region", "direction", "is_surprise_colder_and_calmer",
            "temp_revision", "temp_revision_zscore", "wind_revision", "wind_revision_zscore",
            "solar_revision", "solar_revision_zscore", "source"]
    events = events[keep].sort_values("timestamp")
    events.to_csv(csv_path, index=False)

    print(f"    [OK] Forecast surprise: {len(events)} event(s) (>= {ZSCORE_THRESHOLD} std dev revision on any of "
          f"temp/wind/solar, {NEAR_LEAD_DAYS}d-out forecast vs {FAR_LEAD_DAYS}d-out forecast) across {len(REGIONS)} "
          f"region(s), {start_date or DEFAULT_START} -> {end_date or 'today'} -> {csv_path.name}")
    if len(events):
        print(f"    [i]  {int(events['is_surprise_colder_and_calmer'].sum())} of those are the compound "
              f"'forecast turned colder+calmer' case; total rows scanned = {len(all_regions)}.")
    return len(events)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args()

    default_path = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "europe_weather_forecast_surprise_events.csv"
    fetch_and_update(default_path, start_date=args.start, end_date=args.end)
