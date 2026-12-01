"""
Single entrypoint that refreshes every alt-data source and rebuilds the
correlated spreadsheets -- this is what the scheduled task (see
run_alt_data_refresh.ps1 and register_alt_data_task.ps1 next to it) calls
unattended. Every fetcher here is incremental by default (resumes from
whatever's already on disk, same append+dedup contract as
calendar_fetcher.py), so running this daily is cheap after the first
historical backfill -- it only pulls what's genuinely new.

GDELT is the one exception worth knowing about: it publishes one file per
day, so "new since last run" still means looping over however many days
have passed (normally just 1 on a daily schedule) rather than a single
request like the others.
"""
import sys
import traceback
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disaster_fetcher
import geopolitical_fetcher
import weather_fetcher
import europe_weather_fetcher
import europe_weather_forecast_surprise_fetcher
import central_bank_rate_fetcher
import macro_fred_fetcher
import vix_fetcher
import cot_fetcher
import eia_fetcher
import event_price_correlator

DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "alt_data"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Alt-data refresh started: {Path(__file__).name} ===")

    steps = [
        ("Natural disasters (USGS + NOAA)", lambda: disaster_fetcher.fetch_and_update(DATA_DIR / "disaster_events.csv")),
        ("Geopolitical (GDELT)", lambda: geopolitical_fetcher.fetch_and_update(geopolitical_fetcher.default_output_path())),
        ("Weather (Open-Meteo)", lambda: weather_fetcher.fetch_and_update(DATA_DIR / "weather_events.csv")),
        ("Europe weather (Open-Meteo)", lambda: europe_weather_fetcher.fetch_and_update(DATA_DIR / "europe_weather_events.csv")),
        ("Europe weather, sustained (Open-Meteo)", lambda: europe_weather_fetcher.fetch_and_update_sustained(DATA_DIR / "europe_weather_sustained_events.csv")),
        ("Europe weather, forecast-surprise (Open-Meteo Previous Runs)", lambda: europe_weather_forecast_surprise_fetcher.fetch_and_update(DATA_DIR / "europe_weather_forecast_surprise_events.csv")),
        ("Central bank rate decisions (FRED)", lambda: central_bank_rate_fetcher.fetch_and_update(DATA_DIR / "central_bank_rate_events.csv")),
        ("Macro: yield curve + CPI (FRED)", lambda: macro_fred_fetcher.fetch_and_update(DATA_DIR / "macro_fred_events.csv")),
        ("VIX (CBOE)", lambda: vix_fetcher.fetch_and_update(DATA_DIR / "vix_events.csv")),
        ("CFTC positioning / COT", lambda: cot_fetcher.fetch_and_update(DATA_DIR / "cot_events.csv")),
        ("EIA crude oil inventories", lambda: eia_fetcher.fetch_and_update(DATA_DIR / "eia_crude_stocks_events.csv")),
    ]

    failures = []
    for label, fn in steps:
        print(f"\n[Step] {label}")
        try:
            fn()
        except Exception as e:
            print(f"    [X] {label} FAILED: {e}")
            traceback.print_exc()
            failures.append(label)

    print("\n[Step] Rebuilding correlated spreadsheets")
    try:
        event_price_correlator.run(DATA_DIR)
    except Exception as e:
        print(f"    [X] Correlator FAILED: {e}")
        traceback.print_exc()
        failures.append("Correlator")

    print("\n=== Alt-data refresh finished"
          + (f" -- {len(failures)} step(s) failed: {', '.join(failures)}" if failures else " -- all steps OK")
          + " ===")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
