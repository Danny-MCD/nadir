"""
Joins each alt-data event source against daily commodity prices and writes
the "spreadsheet" this whole package exists to produce: one row per
historical event, with the commodity's price move over the following 1/3/5
trading days sitting right next to it -- built so a human can eyeball a
pattern, or an ML pipeline can consume it directly as labelled training
data, without redoing this join itself.

Price move is computed in TRADING days (rows of the price series), not
calendar days, so a Friday event's "1-day move" is Monday's close, not a
weekend's -- the same logic every EA in this repo already uses when it
reasons about bars rather than calendar time.

Hurricane track points are collapsed from ~6-hourly readings (42,000+ raw
rows) to one row per storm at its peak intensity first -- correlating
every 6-hour position of the same storm against price would just repeat
the same event dozens of times and make the win-rate/pattern math
meaningless. Earthquakes, weather anomalies, and GDELT conflict events are
already one-row-per-event and used as-is.
"""
import sys
from pathlib import Path

import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from commodity_prices import load_all as load_all_commodity_prices
import geopolitical_fetcher
from utils.local_settings import find_data_library_root

FORWARD_WINDOWS = (1, 3, 5)  # trading days after the event


def _price_move_columns(price_df, event_dates):
    """For each event date, returns a DataFrame of columns:
    <COMMODITY>_close_before, <COMMODITY>_move_1d_pct, _move_3d_pct, _move_5d_pct
    price_df must be sorted ascending by date, indexed by date."""
    dates = price_df.index.to_numpy()
    closes = price_df["close"].to_numpy()

    rows = []
    for ev_date in event_dates:
        pos = dates.searchsorted(pd.Timestamp(ev_date).to_datetime64(), side="right") - 1
        if pos < 0 or pos >= len(closes):
            rows.append({"close_before": None, **{f"move_{w}d_pct": None for w in FORWARD_WINDOWS}})
            continue
        base = closes[pos]
        row = {"close_before": base}
        for w in FORWARD_WINDOWS:
            fpos = pos + w
            if fpos < len(closes) and base:
                row[f"move_{w}d_pct"] = round((closes[fpos] - base) / base * 100, 3)
            else:
                row[f"move_{w}d_pct"] = None
        rows.append(row)
    return pd.DataFrame(rows)


def _attach_prices(events_df, date_col, commodity_prices):
    out = events_df.copy()
    for name, price_df in commodity_prices.items():
        moves = _price_move_columns(price_df, out[date_col])
        moves.columns = [f"{name}_{c}" for c in moves.columns]
        moves.index = out.index
        out = pd.concat([out, moves], axis=1)
    return out


def _collapse_hurricanes_to_storms(disaster_df):
    hur = disaster_df[disaster_df["source"] == "noaa_hurricane"].copy()
    if hur.empty:
        return hur
    hur["wind_kt"] = pd.to_numeric(hur["wind_kt"], errors="coerce")
    peak_idx = hur.groupby("storm_id")["wind_kt"].idxmax()
    peaks = hur.loc[peak_idx].copy()
    peaks["event_id"] = peaks["storm_id"] + "_peak"
    return peaks


def build_disaster_spreadsheet(disaster_csv, commodity_prices):
    df = pd.read_csv(disaster_csv, parse_dates=["timestamp"])
    quakes = df[df["source"] == "usgs_earthquake"].copy()
    storms = _collapse_hurricanes_to_storms(df)
    combined = pd.concat([quakes, storms], ignore_index=True, sort=False)
    combined = combined.sort_values("timestamp")
    return _attach_prices(combined, "timestamp", commodity_prices)


def build_geopolitical_spreadsheet(geo_csv, commodity_prices):
    """Event-level detail -- every individual filtered GDELT row (still
    hundreds/day some days), kept for provenance/drill-down rather than
    pattern-spotting. See build_geopolitical_daily_spreadsheet for the
    version actually meant for eyeballing a pattern or training a model."""
    df = pd.read_csv(geo_csv, parse_dates=["timestamp"])
    return _attach_prices(df, "timestamp", commodity_prices)


def build_geopolitical_daily_spreadsheet(geo_csv, commodity_prices):
    """Collapses the (large, noisy) event-level GDELT rows to ONE row per
    day -- a conflict-intensity index rather than hundreds of individual
    skirmish mentions -- which is the actually useful shape for spotting a
    pattern by eye or training a model on: "how conflict-heavy was this
    day, and what did the commodity do next," not "what did wire-service X
    say about actor Y at this specific minute." """
    df = pd.read_csv(geo_csv, parse_dates=["timestamp"])
    daily = df.groupby(df["timestamp"].dt.normalize()).agg(
        conflict_event_count=("event_id", "count"),
        goldstein_min=("GoldsteinScale", "min"),       # most severe single event that day
        goldstein_mean=("GoldsteinScale", "mean"),
        total_mentions=("NumMentions", "sum"),
        total_articles=("NumArticles", "sum"),
        avg_tone=("AvgTone", "mean"),
        countries_involved=("Actor1CountryCode", lambda s: ",".join(sorted(s.dropna().unique()))),
    ).reset_index()
    return _attach_prices(daily, "timestamp", commodity_prices)


def build_weather_spreadsheet(weather_csv, commodity_prices):
    df = pd.read_csv(weather_csv, parse_dates=["timestamp"])
    return _attach_prices(df, "timestamp", commodity_prices)


def run(data_dir, force_price_refresh=False):
    data_dir = Path(data_dir)
    out_dir = data_dir / "correlated"
    out_dir.mkdir(parents=True, exist_ok=True)

    lib_root = find_data_library_root()
    geo_out_dir = (lib_root / "raw" / "geopolitical") if lib_root else out_dir

    print("    [i] Loading commodity price history (GOLD, CRUDEOIL, and the European energy candidates)...")
    prices = load_all_commodity_prices(force_refresh=force_price_refresh)

    # Each job: (source path, builder fn, output path, where it lives).
    # Geopolitical's event-level source/output are large (tens of MB, one
    # row per filtered GDELT event) and live in the shared library, same
    # convention as raw price history -- not the repo. Its DAILY aggregate
    # is small and genuinely meant to be version-controlled, so that one
    # stays in data/alt_data/correlated/ like everything else.
    jobs = [
        (data_dir / "disaster_events.csv", build_disaster_spreadsheet, out_dir / "disasters_vs_price.csv"),
        (geopolitical_fetcher.default_output_path(), build_geopolitical_spreadsheet, geo_out_dir / "geopolitical_vs_price.csv"),
        (geopolitical_fetcher.default_output_path(), build_geopolitical_daily_spreadsheet, out_dir / "geopolitical_daily_vs_price.csv"),
        (data_dir / "weather_events.csv", build_weather_spreadsheet, out_dir / "weather_vs_price.csv"),
        # Europe weather -> energy: build_weather_spreadsheet is reused unchanged (same shape --
        # one row per event, attach every loaded commodity's forward move) against the new source
        # and the 7 new European energy candidates now in commodity_prices.COMMODITY_LOADERS.
        (data_dir / "europe_weather_events.csv", build_weather_spreadsheet, out_dir / "europe_weather_vs_price.csv"),
        # Sustained/cumulative variant (rolling multi-day mean anomaly, collapsed to one row per
        # spell) -- same build_weather_spreadsheet reuse, different source file.
        (data_dir / "europe_weather_sustained_events.csv", build_weather_spreadsheet, out_dir / "europe_weather_sustained_vs_price.csv"),
        # Forecast-surprise variant -- timestamp is already shifted to when the revision was
        # actually knowable (see europe_weather_forecast_surprise_fetcher.py), so _attach_prices'
        # normal "close on/before this date" logic correctly reflects what a trader could act on.
        (data_dir / "europe_weather_forecast_surprise_events.csv", build_weather_spreadsheet, out_dir / "europe_weather_forecast_surprise_vs_price.csv"),
        # Central bank rate decisions (2026-08-17) -- schema-compatible with build_weather_
        # spreadsheet's requirements (a "timestamp" column, that's it), reused unchanged again.
        (data_dir / "central_bank_rate_events.csv", build_weather_spreadsheet, out_dir / "central_bank_rate_vs_price.csv"),
    ]
    for src_path, builder, out_path in jobs:
        if not src_path.exists():
            print(f"    [!] {src_path.name} not found -- run its fetcher first, skipping.")
            continue
        result = builder(src_path, prices)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(out_path, index=False)
        print(f"    [✔] {out_path.name}: {len(result)} row(s) written -> {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-prices", action="store_true")
    args = parser.parse_args()

    default_data_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data"
    run(default_data_dir, force_price_refresh=args.refresh_prices)
