"""
Central bank rate-DECISION fetcher (2026-08-17) -- the third new catalyst
line from the "is there a niche" review, alongside geopolitical-extended
and (attempted, blocked) EU gas storage / Rhine river-level.

The original idea was a genuine forecast-vs-actual "rate SURPRISE" (same
shape as europe_weather_forecast_surprise_fetcher.py), matching what
actually worked best in the weather investigation. That needs a market-
expectation series (economists' consensus forecast for the decision), and
this project's only calendar source -- Forex Factory's free feed, see
calendar_fetcher.py -- explicitly and deliberately never reads its own
actual/forecast/previous fields, and only ever covers the CURRENT week
(no historical archive). A real forecast-surprise series would need a
paid economic calendar provider, which this project has avoided everywhere
else. Adapted instead to the same shape as the disaster fetchers' own
earthquake-MAGNITUDE threshold: a rate CHANGE is itself a discrete, public,
zero-ambiguity event with a real magnitude (basis points), even without a
"surprise vs. consensus" refinement -- a legitimate downgrade from the
original idea, not silently substituted.

Source: FRED's own daily central bank rate series -- genuinely free, no
key, no signup wall, and (unlike a scraped calendar) an authoritative
record of the ACTUAL decision, not a third party's transcription of it:
  - DFEDTARU: Fed funds target range, upper bound (changes only on FOMC
    decision dates; a flat daily series otherwise)
  - ECBDFR:   ECB deposit facility rate (changes only on ECB Governing
    Council decision dates)

An "event" here is any day the series value differs from the prior
published value -- i.e. day-over-day is otherwise always flat, so any
change IS the decision. Values are forward-filled by FRED between
decisions, so consecutive daily rows collapse to one event, not a
multi-day run.
"""
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

# currency: FRED series -- both confirmed live (see this fetcher's build notes) to be genuinely
# free/keyless daily series that only change on real decision dates. A BOE (GBP) equivalent was
# looked for and NOT found as a clean step-function series on FRED (IUDSOIA is SONIA, a market
# rate with daily noise, not a clean decision-only step) -- left out rather than forced.
SERIES = {
    "USD": "DFEDTARU",
    "EUR": "ECBDFR",
}


def _fetch_series(series_id):
    resp = requests.get(FRED_URL.format(series=series_id), timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["value"]).sort_values("date").reset_index(drop=True)


def _extract_decisions(df, currency):
    """Collapses a flat-until-it-changes daily series into one row per
    actual change -- the change ITSELF is the decision date and magnitude."""
    df = df.copy()
    df["prev_value"] = df["value"].shift(1)
    changed = df[(df["prev_value"].notna()) & (df["value"] != df["prev_value"])].copy()
    changed["rate_change_pct"] = (changed["value"] - changed["prev_value"]).round(4)
    changed["direction"] = changed["rate_change_pct"].apply(lambda x: "hike" if x > 0 else "cut")
    changed["event_id"] = currency + "_" + changed["date"].dt.strftime("%Y%m%d")
    changed["timestamp"] = changed["date"]
    changed["currency"] = currency
    changed["new_rate_pct"] = changed["value"]
    changed["source"] = "central_bank_rate_decision"
    return changed[["event_id", "timestamp", "currency", "rate_change_pct", "direction", "new_rate_pct", "source"]]


def fetch_and_update(csv_path):
    """Full refetch each run (FRED series are small, and a rate history can
    matter for the very earliest events too) -- same "small enough to just
    redo" convention as weather_fetcher.py's anomaly recompute."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    all_events = []
    for currency, series_id in SERIES.items():
        print(f"    [i] Fetching {series_id} ({currency} central bank rate) from FRED...")
        raw = _fetch_series(series_id)
        events = _extract_decisions(raw, currency)
        all_events.append(events)
        print(f"    [i] {currency}: {len(events)} rate decision(s) found, "
              f"{events['timestamp'].min().date()} -> {events['timestamp'].max().date()}")

    combined = pd.concat(all_events, ignore_index=True).sort_values("timestamp")
    combined.to_csv(csv_path, index=False)
    print(f"    [OK] Central bank rate decisions: {len(combined)} total event(s) -> {csv_path}")
    return len(combined)


if __name__ == "__main__":
    default_path = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "central_bank_rate_events.csv"
    fetch_and_update(default_path)
