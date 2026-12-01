"""
CBOE's own free, no-key historical VIX archive
(cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv) --
the standard market-wide risk-appetite/regime read, conspicuously absent
from this pipeline given how much regime-awareness work already exists
elsewhere (Azimuth's GMM market_regime classifier). A single request
covers the whole history back to 1990, same "one request, years of data"
shape as Open-Meteo's archive endpoint.
"""
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

VIX_CSV_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"


def fetch_and_update(csv_path):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    resp = requests.get(VIX_CSV_URL, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    df.columns = [c.strip().lower() for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["date"])
    df["event_id"] = "VIX_" + df["timestamp"].dt.strftime("%Y%m%d")
    df["source"] = "cboe_vix"
    out = df[["event_id", "timestamp", "open", "high", "low", "close", "source"]].sort_values("timestamp")
    out.to_csv(csv_path, index=False)

    print(f"    [OK] VIX (CBOE): {len(out)} daily observation(s), "
          f"{out['timestamp'].min().date()} -> {out['timestamp'].max().date()} -> {csv_path.name}")
    return len(out)


if __name__ == "__main__":
    fetch_and_update(Path(__file__).resolve().parents[4] / "data" / "alt_data" / "vix_events.csv")
