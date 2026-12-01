"""
Geopolitical/conflict event fetcher, built on GDELT's 2.0 Event Database --
genuinely free, no API key or signup wall, updated continuously (GDELT
publishes new files every 15 minutes; this uses the once-daily bulk export,
which is enough for a daily-close commodity correlation).

GDELT publishes one zipped CSV per calendar day at a fixed, guessable URL
(http://data.gdeltproject.org/events/YYYYMMDD.export.CSV.zip), tab-separated,
no header row -- the column layout used below was confirmed empirically
against a real file (2026-08-01) rather than assumed from memory, since
GDELT's own documented schema has drifted from what's actually published
more than once historically.

Filtered to QuadClass == 4 ("Material Conflict" -- GDELT's own top-level
classification, a direct proxy for the CAMEO 18/19/20 "Assault / Fight /
Mass violence" root codes) AND at least one actor from an oil-relevant
country watchlist, so the output is a tractable "did something conflict-
shaped happen involving an oil-relevant actor today" table instead of the
full, mostly-irrelevant global event stream (tens of thousands of rows/day
before filtering).

Because this is one file per DAY rather than one request for an entire
range (unlike the earthquake/hurricane fetchers), a full multi-year
backfill means looping over that many URLs -- fetch_and_update() therefore
writes incrementally after every day and can resume a partial backfill
picking up right where it left off, rather than needing to restart from
scratch if interrupted.
"""
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.local_settings import find_data_library_root

GDELT_DAY_URL = "http://data.gdeltproject.org/events/{date}.export.CSV.zip"

# Confirmed empirically against a real GDELT 2.0 daily export (see module
# docstring) -- 58 tab-separated fields, no header row.
COLUMNS = [
    "GlobalEventID", "SQLDATE", "MonthYear", "Year", "FractionDate",
    "Actor1Code", "Actor1Name", "Actor1CountryCode",
    "Actor1KnownGroupCode", "Actor1EthnicCode", "Actor1Religion1Code", "Actor1Religion2Code",
    "Actor1Type1Code", "Actor1Type2Code", "Actor1Type3Code",
    "Actor2Code", "Actor2Name", "Actor2CountryCode",
    "Actor2KnownGroupCode", "Actor2EthnicCode", "Actor2Religion1Code", "Actor2Religion2Code",
    "Actor2Type1Code", "Actor2Type2Code", "Actor2Type3Code",
    "IsRootEvent", "EventCode", "EventBaseCode", "EventRootCode", "QuadClass",
    "GoldsteinScale", "NumMentions", "NumSources", "NumArticles", "AvgTone",
    "Actor1Geo_Type", "Actor1Geo_FullName", "Actor1Geo_CountryCode", "Actor1Geo_ADM1Code",
    "Actor1Geo_Lat", "Actor1Geo_Long", "Actor1Geo_FeatureID",
    "Actor2Geo_Type", "Actor2Geo_FullName", "Actor2Geo_CountryCode", "Actor2Geo_ADM1Code",
    "Actor2Geo_Lat", "Actor2Geo_Long", "Actor2Geo_FeatureID",
    "ActionGeo_Type", "ActionGeo_FullName", "ActionGeo_CountryCode", "ActionGeo_ADM1Code",
    "ActionGeo_Lat", "ActionGeo_Long", "ActionGeo_FeatureID",
    "DATEADDED", "SOURCEURL",
]

# 3-letter Actor CountryCode values (distinct from the 2-letter FIPS codes
# GDELT uses in the Geo_CountryCode fields) for countries whose conflict
# events plausibly move crude oil -- major producers, chokepoint states,
# and countries under sanctions/supply-risk scrutiny. Not exhaustive by
# design: a shorter, deliberate watchlist beats catching every skirmish
# on earth and drowning the real signal.
OIL_RELEVANT_COUNTRIES = {
    "RUS", "SAU", "IRN", "IRQ", "LBY", "VEN", "NGA", "UKR", "ISR", "SYR",
    "YEM", "KWT", "ARE", "QAT", "AZE", "KAZ", "COL", "ECU", "DZA", "AGO",
}

MIN_MENTIONS = 15  # cuts single-blog-post noise; a real oil-relevant conflict
                    # event picked up by wire services clears this easily


def _day_url(date):
    return GDELT_DAY_URL.format(date=pd.Timestamp(date).strftime("%Y%m%d"))


def fetch_day(date):
    """Downloads and filters one day's GDELT export. Returns an empty
    DataFrame (not an error) for a day GDELT hasn't published yet or a
    transient miss -- callers decide whether that should stop a backfill."""
    url = _day_url(date)
    resp = requests.get(url, timeout=60)
    if resp.status_code != 200:
        return None  # signals "not available" distinctly from "available but empty"
    try:
        with zipfile.ZipFile(BytesIO(resp.content)) as z:
            inner = z.namelist()[0]
            with z.open(inner) as f:
                df = pd.read_csv(f, sep="\t", header=None, names=COLUMNS,
                                  dtype=str, na_filter=False, low_memory=False)
    except zipfile.BadZipFile:
        return None

    df["QuadClass"] = pd.to_numeric(df["QuadClass"], errors="coerce")
    df["NumMentions"] = pd.to_numeric(df["NumMentions"], errors="coerce")
    df["GoldsteinScale"] = pd.to_numeric(df["GoldsteinScale"], errors="coerce")
    df["AvgTone"] = pd.to_numeric(df["AvgTone"], errors="coerce")

    is_conflict = df["QuadClass"] == 4
    is_oil_relevant = df["Actor1CountryCode"].isin(OIL_RELEVANT_COUNTRIES) | \
                       df["Actor2CountryCode"].isin(OIL_RELEVANT_COUNTRIES) | \
                       df["ActionGeo_CountryCode"].isin(OIL_RELEVANT_COUNTRIES)  # not FIPS-matched
                       # on purpose (Actor codes carry most of the useful signal)
    has_coverage = df["NumMentions"] >= MIN_MENTIONS

    filtered = df[is_conflict & is_oil_relevant & has_coverage].copy()
    if filtered.empty:
        return filtered

    filtered["timestamp"] = pd.to_datetime(filtered["SQLDATE"], format="%Y%m%d")
    keep = ["GlobalEventID", "timestamp", "Actor1Name", "Actor1CountryCode",
            "Actor2Name", "Actor2CountryCode", "EventCode", "GoldsteinScale",
            "NumMentions", "NumArticles", "AvgTone", "ActionGeo_FullName", "SOURCEURL"]
    filtered = filtered[keep].rename(columns={"GlobalEventID": "event_id"})
    filtered["source"] = "gdelt_conflict"
    return filtered


def fetch_and_update(csv_path, start_date=None, end_date=None, max_days=None):
    """Loops day-by-day, writing after each successful day (dedup on
    event_id) so a long backfill can be safely interrupted and resumed --
    re-running just picks up the day after whatever's already on disk."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if start_date is None:
        if csv_path.exists():
            existing = pd.read_csv(csv_path, parse_dates=["timestamp"])
            start_date = (existing["timestamp"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            start_date = (pd.Timestamp.utcnow() - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    if end_date is None:
        end_date = (pd.Timestamp.utcnow() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # yesterday: today's file may not exist yet

    date_range = pd.date_range(start_date, end_date, freq="D")
    if max_days:
        date_range = date_range[:max_days]

    total_added = 0
    misses = 0
    for d in date_range:
        day_df = fetch_day(d)
        if day_df is None:
            misses += 1
            continue
        if day_df.empty:
            continue
        if csv_path.exists():
            existing = pd.read_csv(csv_path, parse_dates=["timestamp"])
            combined = pd.concat([existing, day_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["event_id"], keep="first")
            added = len(combined) - len(existing)
        else:
            combined = day_df.drop_duplicates(subset=["event_id"], keep="first")
            added = len(combined)
        combined = combined.sort_values("timestamp")
        combined.to_csv(csv_path, index=False)
        total_added += added

    print(f"    [✔] Geopolitical: {total_added} new conflict event(s) added across "
          f"{len(date_range) - misses}/{len(date_range)} day(s) fetched ({start_date} -> {end_date}) -> {csv_path.name}")
    if misses:
        print(f"    [i] {misses} day(s) not yet published by GDELT (normal for very recent dates) -- will pick up next run.")
    return total_added


def default_output_path():
    """This one lives in the shared OneDrive library, not the git repo --
    at 170,000+ raw filtered events it's tens of MB, the same "bulk data
    belongs in the library, not the repo" convention already used for raw
    price history (see .gitignore's data/raw/ exclusion). The much smaller
    daily aggregate that event_price_correlator.py derives from this DOES
    live in the repo (data/alt_data/correlated/geopolitical_daily_vs_price.csv)
    since that one's genuinely small and the thing actually meant to be
    version-controlled and eyeballed."""
    root = find_data_library_root()
    if root is None:
        # Fall back to the repo if the library isn't mounted on this
        # machine yet, rather than hard-failing -- still usable locally,
        # just not shared until the library path resolves.
        return Path(__file__).resolve().parents[4] / "data" / "alt_data" / "geopolitical_events.csv"
    return root / "raw" / "geopolitical" / "geopolitical_events.csv"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--max-days", type=int, default=None)
    args = parser.parse_args()

    fetch_and_update(default_output_path(), start_date=args.start, end_date=args.end, max_days=args.max_days)
