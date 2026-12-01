"""
Natural-disaster event fetcher: earthquakes (USGS) + Atlantic hurricanes
(NOAA HURDAT2), both genuinely free with no API key or signup wall.

USGS earthquakes: a single request can cover years of history filtered by
magnitude, so this needs no per-day looping -- fetch_and_update() just asks
for everything since the last row already on disk (or a caller-supplied
start date for the first-ever backfill).

NOAA HURDAT2: NHC's official best-track database, one bulk text file
covering 1851-present, re-published under a filename that changes every
time NOAA issues a new version (e.g. hurdat2-1851-2024-040425.txt) -- the
exact filename is discovered by scraping NHC's own index page rather than
hardcoded, so this doesn't silently break next time NOAA re-publishes it.

Both follow the same append+dedup-against-a-growing-CSV pattern as
calendar_fetcher.py: safe to re-run on a schedule, each run only adds
what's genuinely new.
"""
import re
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
NHC_INDEX_URL = "https://www.nhc.noaa.gov/data/hurdat/"
DEFAULT_MIN_MAGNITUDE = 5.5  # roughly the threshold where a quake starts to
                             # carry real economic/infrastructure risk
DEFAULT_BACKFILL_START = "2015-01-01"


def _dedup_append(csv_path, new_rows, id_col):
    csv_path = Path(csv_path)
    if new_rows.empty:
        return 0
    new_rows = new_rows.copy()
    new_rows["timestamp"] = pd.to_datetime(new_rows["timestamp"])
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing["timestamp"] = pd.to_datetime(existing["timestamp"], format="mixed", errors="coerce")
        combined = pd.concat([existing, new_rows], ignore_index=True)
        combined = combined.drop_duplicates(subset=[id_col], keep="first")
        added = len(combined) - len(existing)
    else:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined = new_rows.drop_duplicates(subset=[id_col], keep="first")
        added = len(combined)
    combined = combined.sort_values("timestamp")
    combined.to_csv(csv_path, index=False)
    return added


def fetch_earthquakes(csv_path, min_magnitude=DEFAULT_MIN_MAGNITUDE, start_date=None):
    """Pulls every M>=min_magnitude quake since start_date (or since the
    last quake already on disk, whichever is more recent) in one request."""
    csv_path = Path(csv_path)
    if start_date is None:
        if csv_path.exists():
            # parse_dates on read_csv can silently leave this column as
            # object/string dtype when the file mixes earthquake and
            # hurricane rows with slightly different timestamp formatting
            # (seen live) -- pd.to_datetime as an explicit second pass
            # guarantees a real Timestamp regardless of what read_csv inferred.
            existing = pd.read_csv(csv_path)
            existing["timestamp"] = pd.to_datetime(existing["timestamp"], format="mixed", errors="coerce")
            quakes = existing[existing["source"] == "usgs_earthquake"]
            start_date = quakes["timestamp"].max().strftime("%Y-%m-%d") if not quakes.empty else DEFAULT_BACKFILL_START
        else:
            start_date = DEFAULT_BACKFILL_START

    params = {
        "format": "geojson",
        "starttime": start_date,
        "endtime": pd.Timestamp.utcnow().strftime("%Y-%m-%d"),
        "minmagnitude": min_magnitude,
        "orderby": "time-asc",
    }
    resp = requests.get(USGS_URL, params=params, timeout=60)
    resp.raise_for_status()
    features = resp.json().get("features", [])

    rows = []
    for f in features:
        p = f["properties"]
        g = f.get("geometry", {}).get("coordinates", [None, None, None])
        rows.append({
            "event_id": f.get("id"),
            "timestamp": pd.to_datetime(p["time"], unit="ms", utc=True).tz_localize(None),
            "magnitude": p.get("mag"),
            "place": p.get("place"),
            "lon": g[0], "lat": g[1], "depth_km": g[2],
            "tsunami_flag": p.get("tsunami"),
            "significance": p.get("sig"),
            "source": "usgs_earthquake",
        })
    new_rows = pd.DataFrame(rows)
    added = _dedup_append(csv_path, new_rows, id_col="event_id")
    print(f"    [✔] Earthquakes: {added} new event(s) added (M>={min_magnitude}, since {start_date}) -> {csv_path.name}")
    return added


def _latest_hurdat2_url():
    resp = requests.get(NHC_INDEX_URL, timeout=30)
    resp.raise_for_status()
    names = sorted(set(re.findall(r"hurdat2-\d{4}-\d{4}-\d{6}\.txt", resp.text)))
    if not names:
        raise RuntimeError(f"Couldn't find a hurdat2-*.txt filename on {NHC_INDEX_URL} -- NHC may have restructured the page.")
    return NHC_INDEX_URL + names[-1]  # fixed-width names sort correctly lexicographically


def fetch_hurricanes(csv_path, min_category=1):
    """HURDAT2 is a single bulk file (full 1851-present history), re-parsed
    in full each run -- cheap (a few MB of text) compared to re-downloading
    it, and NOAA only re-publishes it a handful of times a year anyway."""
    url = _latest_hurdat2_url()
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    lines = resp.text.splitlines()

    rows = []
    storm_id, storm_name = None, None
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4 and parts[0][:2] in ("AL", "EP", "CP"):
            # Header line: AL092023,         IDALIA,     36,
            storm_id, storm_name = parts[0], parts[1]
            continue
        if len(parts) < 21 or storm_id is None:
            continue
        date_str, time_str = parts[0], parts[1]
        status, lat_str, lon_str, wind_str = parts[3], parts[4], parts[5], parts[6]
        try:
            wind_kt = float(wind_str)
        except ValueError:
            continue
        category = _saffir_simpson(wind_kt)
        if category < min_category:
            continue
        try:
            ts = pd.to_datetime(date_str + time_str, format="%Y%m%d%H%M")
        except ValueError:
            continue
        lat = float(lat_str[:-1]) * (1 if lat_str.endswith("N") else -1)
        lon = float(lon_str[:-1]) * (-1 if lon_str.endswith("W") else 1)
        rows.append({
            "event_id": f"{storm_id}_{date_str}{time_str}",
            "timestamp": ts,
            "storm_id": storm_id,
            "storm_name": storm_name,
            "status": status,
            "category": category,
            "wind_kt": wind_kt,
            "lat": lat, "lon": lon,
            "source": "noaa_hurricane",
        })

    new_rows = pd.DataFrame(rows)
    added = _dedup_append(csv_path, new_rows, id_col="event_id")
    print(f"    [✔] Hurricanes: {added} new/updated track point(s) (category>={min_category}) from {url.rsplit('/', 1)[-1]} -> {Path(csv_path).name}")
    return added


def _saffir_simpson(wind_kt):
    if wind_kt >= 137: return 5
    if wind_kt >= 113: return 4
    if wind_kt >= 96:  return 3
    if wind_kt >= 83:  return 2
    if wind_kt >= 64:  return 1
    if wind_kt >= 34:  return 0  # tropical storm, sub-hurricane
    return -1  # tropical depression or weaker


def fetch_and_update(csv_path, min_magnitude=DEFAULT_MIN_MAGNITUDE, min_hurricane_category=0):
    """Combined entrypoint -- both sub-fetchers write into the same
    disaster_events.csv, matching the schema convention in event_price_correlator.py."""
    a = fetch_earthquakes(csv_path, min_magnitude=min_magnitude)
    b = fetch_hurricanes(csv_path, min_category=min_hurricane_category)
    return a + b


if __name__ == "__main__":
    default_path = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "disaster_events.csv"
    fetch_and_update(default_path)
