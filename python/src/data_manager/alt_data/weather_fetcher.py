"""
Weather event fetcher, built on Open-Meteo's free historical archive API
(ERA5 reanalysis, no API key, no signup, generous free-tier rate limits for
non-commercial use) -- unlike GDELT, one request covers years of daily data
for a location, so this needs no per-day looping.

Scope is deliberately narrow rather than "every commodity's weather":
four US Gulf Coast / Permian Basin locations that between them cover WTI's
actual production, storage, and refining geography -- the same reasoning
CrudeOIL's price already reflects. Raw temperature isn't a signal by
itself; what matters is DEVIATION from what's normal for that calendar day
("unusually hot or cold", per the original ask), so this computes a same-
day-of-year anomaly against a rolling climatological mean built from the
fetched history itself, and flags a day as an "event" only when that
anomaly clears a threshold -- the weather equivalent of the "surprise vs.
consensus" framing the rest of this pipeline already uses for news.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openmeteo_client import get_with_retry

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# name -> (lat, lon, why it matters for CrudeOIL)
REGIONS = {
    "Cushing_OK":    (35.9851, -96.7767, "WTI physical delivery/storage hub"),
    "Midland_TX":    (31.9973, -102.0779, "Permian Basin production heartland"),
    "Houston_TX":    (29.7604, -95.3698, "Gulf Coast refining capacity + hurricane exposure"),
    "NewOrleans_LA": (29.9511, -90.0715, "Gulf Coast refining/shipping + hurricane landfall zone"),
}

DEFAULT_START = "2016-01-01"  # matches GOLD's coverage in commodity_prices.py
ANOMALY_WINDOW_DAYS = 15   # +/- days around the same calendar day, across all years, for the "normal"
ANOMALY_THRESHOLD_C = 8.0  # how far from that normal counts as an "event" -- a genuine cold-snap/
                            # heatwave magnitude, not routine day-to-day variation


def fetch_region_history(region, start_date=None, end_date=None):
    lat, lon, _why = REGIONS[region]
    start_date = start_date or DEFAULT_START
    end_date = end_date or pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start_date, "end_date": end_date,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max",
        "timezone": "UTC",
    }
    resp = get_with_retry(ARCHIVE_URL, params, timeout=60)
    daily = resp.json()["daily"]
    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["time"])
    df["region"] = region
    return df.drop(columns=["time"])


def _add_anomaly(df):
    """Same-calendar-day climatological mean (+/- ANOMALY_WINDOW_DAYS,
    pooled across every year in the fetched history) minus this year's
    actual, per region -- computed on temperature_2m_max as the primary
    "how hot/cold was this day" read."""
    df = df.sort_values("date").copy()
    df["day_of_year"] = df["date"].dt.dayofyear
    out = []
    for region, g in df.groupby("region"):
        g = g.set_index("date")
        normals = []
        for doy in g["day_of_year"]:
            lo, hi = (doy - ANOMALY_WINDOW_DAYS) % 366, (doy + ANOMALY_WINDOW_DAYS) % 366
            if lo <= hi:
                mask = g["day_of_year"].between(lo, hi)
            else:  # window wraps around new year
                mask = (g["day_of_year"] >= lo) | (g["day_of_year"] <= hi)
            normals.append(g.loc[mask, "temperature_2m_max"].mean())
        g = g.reset_index()
        g["climatological_normal_max_c"] = normals
        g["temp_anomaly_c"] = g["temperature_2m_max"] - g["climatological_normal_max_c"]
        out.append(g)
    return pd.concat(out, ignore_index=True)


def fetch_and_update(csv_path, start_date=None, end_date=None):
    """Full re-fetch + re-derive per run rather than incremental append --
    unlike the event fetchers, the anomaly for EVERY day depends on the
    whole history's climatological normal, so partial appends would need
    to recompute past anomalies anyway. Cheap: 4 regions x 1 request each,
    even for a decade of daily data."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    for region in REGIONS:
        print(f"    [i] Fetching {region} ({REGIONS[region][2]})...")
        frames.append(fetch_region_history(region, start_date, end_date))
    all_regions = pd.concat(frames, ignore_index=True)
    with_anomaly = _add_anomaly(all_regions)

    events = with_anomaly[with_anomaly["temp_anomaly_c"].abs() >= ANOMALY_THRESHOLD_C].copy()
    events["event_id"] = events["region"] + "_" + events["date"].dt.strftime("%Y%m%d")
    events["direction"] = events["temp_anomaly_c"].apply(lambda x: "unusually_hot" if x > 0 else "unusually_cold")
    events = events.rename(columns={"date": "timestamp"})
    events["source"] = "openmeteo_weather_anomaly"
    keep = ["event_id", "timestamp", "region", "direction", "temp_anomaly_c",
            "temperature_2m_max", "temperature_2m_min", "climatological_normal_max_c",
            "precipitation_sum", "windspeed_10m_max", "source"]
    events = events[keep].sort_values("timestamp")
    events.to_csv(csv_path, index=False)

    print(f"    [✔] Weather: {len(events)} anomaly day(s) (>= +/-{ANOMALY_THRESHOLD_C}C vs. climatological normal) "
          f"across {len(REGIONS)} region(s), {start_date or DEFAULT_START} -> {end_date or 'today'} -> {csv_path.name}")
    return len(events)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args()

    default_path = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "weather_events.csv"
    fetch_and_update(default_path, start_date=args.start, end_date=args.end)
