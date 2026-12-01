"""
Two more free FRED series, on the same no-key CSV endpoint
central_bank_rate_fetcher.py already proved out
(fred.stlouisfed.org/graph/fredgraph.csv?id=...) -- continuous macro
series rather than discrete decision events, so they get their own
fetcher instead of being bolted onto that one's event-log shape.

- **Yield curve (T10Y2Y)**: 10-year minus 2-year Treasury spread, daily.
  A standard recession/regime indicator -- genuinely different in kind
  from anything else in this pipeline (a market-implied macro read, not
  news/weather/positioning).
- **CPI inflation (CPIAUCSL)**: headline US CPI index level, monthly.
  The actual data central bank rate decisions are reacting to, not the
  reaction itself -- complements central_bank_rate_fetcher.py rather
  than duplicating it.

Both are continuous series (a value every trading day / every month),
not sparse events -- stored as one long (date, series, value) table so
alt_data_features.py's MacroFeatures can look either up the same way.
"""
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# name used in the output CSV's 'series' column -> FRED series ID
SERIES = {
    "yield_curve_10y2y": "T10Y2Y",
    "cpi_inflation": "CPIAUCSL",
}


def fetch_series(series_id):
    resp = requests.get(FRED_CSV_URL, params={"id": series_id}, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # FRED uses "." for missing days
    return df.dropna(subset=["date", "value"])


def fetch_and_update(csv_path):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    for name, series_id in SERIES.items():
        print(f"    [i] Fetching {series_id} ({name}) from FRED...")
        df = fetch_series(series_id)
        df["series"] = name
        df = df.rename(columns={"date": "timestamp"})
        df["event_id"] = name + "_" + df["timestamp"].dt.strftime("%Y%m%d")
        df["source"] = "fred_" + name
        frames.append(df[["event_id", "timestamp", "series", "value", "source"]])
        print(f"    [i] {name}: {len(df)} observation(s), "
              f"{df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")

    combined = pd.concat(frames, ignore_index=True).sort_values(["series", "timestamp"])
    combined.to_csv(csv_path, index=False)
    print(f"    [OK] Macro (FRED): {len(combined)} total observation(s) across {len(SERIES)} series -> {csv_path.name}")
    return len(combined)


if __name__ == "__main__":
    fetch_and_update(Path(__file__).resolve().parents[4] / "data" / "alt_data" / "macro_fred_events.csv")
