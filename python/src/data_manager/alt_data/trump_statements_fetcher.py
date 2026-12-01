"""
Daily "Trump-coverage" signal from GDELT, built to test a specific
hypothesis raised live: that Trump's public comments move CrudeOIL by
shifting sentiment/expectation even with "no real movement on the
ground" (his framing, re: the Strait of Hormuz situation) -- i.e. a
different mechanism from geopolitical_fetcher.py's actual-conflict-event
signal, worth testing as a separate, independent candidate.

GDELT does NOT reliably tag Trump by name in its structured actor fields
-- Actor1Name/Actor2Name use CAMEO role codes (PRESIDENT, CABINET,
ATTORNEY, SENATOR, ...), not "TRUMP" (confirmed empirically against a
real day's file: zero rows matched on the actor-name fields). The
reliable proxy is SOURCEURL containing "trump" -- confirmed ~4,000 of
~69,000 events on a sample day. This is a coverage-volume/tone signal
("how much, and how negatively-toned, is the day's Trump-related
coverage"), not a structured-actor conflict signal like
geopolitical_fetcher.py -- a genuinely different, complementary
hypothesis, not a refinement of the existing one.

Two daily counts are tracked per day:
  trump_mentions       -- every GDELT event whose source URL mentions Trump
  trump_oil_mentions   -- the subset ALSO mentioning an oil/energy/Hormuz/
                          Iran/sanctions keyword, i.e. Trump coverage in
                          an oil-relevant context specifically
plus the mean AvgTone of each subset (more negative = more alarming
coverage), which is what the "designed to affect prices" hypothesis is
really about -- tone/volume of talk, not a structured conflict event.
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
from utils.local_settings import find_data_library_root  # noqa: E402  (path inserted above)

GDELT_DAY_URL = "http://data.gdeltproject.org/events/{date}.export.CSV.zip"
OIL_KEYWORDS = ("oil", "crude", "opec", "hormuz", "iran", "energy", "gasoline", "petroleum", "sanction")


def _day_url(date):
    return GDELT_DAY_URL.format(date=pd.Timestamp(date).strftime("%Y%m%d"))


def fetch_day(date):
    url = _day_url(date)
    resp = requests.get(url, timeout=60)
    if resp.status_code != 200:
        return None
    try:
        with zipfile.ZipFile(BytesIO(resp.content)) as z:
            with z.open(z.namelist()[0]) as f:
                # Only the columns actually needed (by position -- see
                # geopolitical_fetcher.py's COLUMNS list for the full,
                # empirically-confirmed 58-column schema): 32=NumMentions,
                # 34=AvgTone, 57=SOURCEURL.
                df = pd.read_csv(f, sep="\t", header=None, usecols=[32, 34, 57],
                                  names=["NumMentions", "AvgTone", "SOURCEURL"],
                                  dtype={"SOURCEURL": str}, na_filter=False, low_memory=False)
    except zipfile.BadZipFile:
        return None

    df["AvgTone"] = pd.to_numeric(df["AvgTone"], errors="coerce")
    url_lower = df["SOURCEURL"].str.lower()
    trump = df[url_lower.str.contains("trump", na=False)]
    if trump.empty:
        return {"timestamp": pd.Timestamp(date).normalize(), "trump_mentions": 0, "trump_avg_tone": None,
                "trump_oil_mentions": 0, "trump_oil_avg_tone": None}

    oil_mask = trump["SOURCEURL"].str.lower().str.contains("|".join(OIL_KEYWORDS), na=False)
    trump_oil = trump[oil_mask]

    return {
        "timestamp": pd.Timestamp(date).normalize(),
        "trump_mentions": len(trump),
        "trump_avg_tone": round(trump["AvgTone"].mean(), 3) if not trump.empty else None,
        "trump_oil_mentions": len(trump_oil),
        "trump_oil_avg_tone": round(trump_oil["AvgTone"].mean(), 3) if not trump_oil.empty else None,
    }


def default_output_path():
    root = find_data_library_root()
    base = (root / "raw" / "geopolitical") if root else (Path(__file__).resolve().parents[4] / "data" / "alt_data")
    return base / "trump_statements_daily.csv"


def fetch_and_update(csv_path, start_date=None, end_date=None, max_days=None):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if start_date is None:
        if csv_path.exists():
            existing = pd.read_csv(csv_path, parse_dates=["timestamp"])
            start_date = (existing["timestamp"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            start_date = (pd.Timestamp.utcnow() - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    if end_date is None:
        end_date = (pd.Timestamp.utcnow() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    date_range = pd.date_range(start_date, end_date, freq="D")
    if max_days:
        date_range = date_range[:max_days]

    rows, misses = [], 0
    for d in date_range:
        row = fetch_day(d)
        if row is None:
            misses += 1
            continue
        rows.append(row)
        # write incrementally every 30 days so a long backfill can resume
        if len(rows) % 30 == 0:
            _append_write(csv_path, rows)
            rows = []
    if rows:
        _append_write(csv_path, rows)

    print(f"    [✔] Trump-coverage: {len(date_range) - misses}/{len(date_range)} day(s) fetched "
          f"({start_date} -> {end_date}) -> {csv_path.name}")
    if misses:
        print(f"    [i] {misses} day(s) not yet published by GDELT -- will pick up next run.")


def _append_write(csv_path, rows):
    new_df = pd.DataFrame(rows)
    if csv_path.exists():
        existing = pd.read_csv(csv_path, parse_dates=["timestamp"])
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp"], keep="last")
    else:
        combined = new_df
    combined = combined.sort_values("timestamp")
    combined.to_csv(csv_path, index=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--max-days", type=int, default=None)
    args = parser.parse_args()

    fetch_and_update(default_output_path(), start_date=args.start, end_date=args.end, max_days=args.max_days)
