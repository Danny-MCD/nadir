"""
US EIA (Energy Information Administration) weekly crude oil inventory
data -- a more direct CrudeOIL fundamental than conflict intensity
(supply/demand balance itself, not a proxy for it). Free, but unlike
every other source in this pipeline it genuinely needs a registered API
key -- EIA's v2 API has no keyless CSV export the way FRED/CBOE/CFTC do.

Same category as the broker price feed already documented in this
repo's README: free, but requires a one-time account, not a paid data
subscription. Getting a key takes about 30 seconds, no approval wait:
https://www.eia.gov/opendata/register.php

This fetcher looks for the key in, in order: the EIA_API_KEY environment
variable, then this machine's local config (see utils/local_settings.py
-- same gitignored-per-machine pattern used for the Data Library path).
If neither is set, it prints how to fix that and returns cleanly rather
than raising -- "not configured yet" isn't a failure the way a broken
request would be, so run_alt_data_refresh.py shouldn't report it as one.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.local_settings import load_local_setting

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

EIA_SERIES_URL = "https://api.eia.gov/v2/petroleum/stoc/wstk/data/"
SERIES_ID = "WCESTUS1"  # weekly US ending stocks of crude oil, excl. SPR


def _get_api_key():
    return os.environ.get("EIA_API_KEY") or load_local_setting("eia_api_key")


def fetch_and_update(csv_path):
    api_key = _get_api_key()
    if not api_key:
        print("    [i] No EIA API key configured -- skipping (this source needs one, unlike the "
              "others). Get a free key in ~30s at https://www.eia.gov/opendata/register.php, "
              "then set the EIA_API_KEY environment variable or save it via "
              "utils.local_settings.save_local_setting('eia_api_key', '<key>').")
        return 0

    params = {
        "api_key": api_key,
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": SERIES_ID,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
    }
    resp = requests.get(EIA_SERIES_URL, params=params, timeout=30)
    resp.raise_for_status()
    rows = resp.json().get("response", {}).get("data", [])
    if not rows:
        print("    [!] EIA API returned no rows -- check the key/series ID are still valid.")
        return 0

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["period"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["timestamp", "value"]).sort_values("timestamp")
    df["event_id"] = "CRUDEOIL_STOCKS_" + df["timestamp"].dt.strftime("%Y%m%d")
    df["series"] = "crude_oil_stocks_ex_spr"
    df["source"] = "eia_petroleum_stocks"

    out = df[["event_id", "timestamp", "series", "value", "source"]]
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(csv_path, index=False)

    print(f"    [OK] EIA crude oil stocks: {len(out)} weekly observation(s), "
          f"{out['timestamp'].min().date()} -> {out['timestamp'].max().date()} -> {csv_path.name}")
    return len(out)


if __name__ == "__main__":
    fetch_and_update(Path(__file__).resolve().parents[4] / "data" / "alt_data" / "eia_crude_stocks_events.csv")
