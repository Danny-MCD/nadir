"""
CFTC Commitment of Traders (COT) "Legacy Futures Only" report -- free, no
key, no signup (cftc.gov publishes it as a public service). Weekly
snapshot of how large speculators vs. commercial hedgers are positioned
in each futures market -- genuinely different in kind from anything else
in this pipeline: positioning, not price/news/weather.

WHY "LEGACY FUTURES ONLY" -- the simplest of CFTC's several COT report
variants (Legacy/Disaggregated/Financial), splitting traders into just
two camps: "Non-Commercial" (large speculators -- funds, the "smart
money vs. crowd" read this fetcher exists to capture) and "Commercial"
(hedgers -- producers/end-users trading to offset real exposure, not to
speculate). The finer Disaggregated/Financial breakdowns exist but add
complexity this project doesn't need yet.

HISTORY SHAPE -- CFTC publishes one bulk zip per calendar year
(deacot{YYYY}.zip) plus a single live text file for the year in
progress (deafut.txt). Same "expensive backfill once, cheap incremental
after" pattern as every other fetcher here: each year's zip is fetched
and cached once; only the current year's live file is re-pulled on
every run.

CAUSALITY -- important and specific to this source: the report date is
a Tuesday, but CFTC doesn't actually publish it until the following
Friday (a real ~3 day gap, unlike this pipeline's other daily sources
which are same-day-close aggregates). alt_data_features.py's
COTFeatures uses a 4-day lag for this reason, not the generic 1-day lag
everything else here uses -- see that module for the enforcement.
"""
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

HISTORY_ZIP_URL = "https://www.cftc.gov/files/dea/history/deacot{year}.zip"
CURRENT_YEAR_TXT_URL = "https://www.cftc.gov/dea/newcot/deafut.txt"
DEFAULT_START_YEAR = 2016  # matches GOLD's own coverage start elsewhere in this pipeline

# output currency/instrument label -> exact CFTC Market_and_Exchange_Names string
WATCHLIST = {
    "EUR": "EURO FX - CHICAGO MERCANTILE EXCHANGE",
    "GBP": "BRITISH POUND - CHICAGO MERCANTILE EXCHANGE",
    "JPY": "JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE",
    "CHF": "SWISS FRANC - CHICAGO MERCANTILE EXCHANGE",
    "CAD": "CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE",
    "AUD": "AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE",
    "GOLD": "GOLD - COMMODITY EXCHANGE INC.",
    "CRUDEOIL": "WTI-PHYSICAL - NEW YORK MERCANTILE EXCHANGE",
}

# Legacy report column layout is fixed-position, no header row in the raw
# file -- these are the 0-indexed columns actually needed; everything
# else (the _Old_/_Other_ variants, region/commodity codes) is ignored.
COL_NAMES = "market_and_exchange_names"
COL_DATE = "report_date"
COL_OI = "open_interest_all"
COL_NC_LONG = "noncomm_long"
COL_NC_SHORT = "noncomm_short"
COL_C_LONG = "comm_long"
COL_C_SHORT = "comm_short"


_LEGACY_USECOLS = [0, 2, 7, 8, 9, 11, 12]  # names, report_date, OI, NC long/short, Comm long/short -- see module docstring


def _parse_legacy_txt(text):
    raw = pd.read_csv(io.StringIO(text), header=None, quotechar='"', usecols=_LEGACY_USECOLS)
    df = pd.DataFrame({
        COL_NAMES: raw[0].astype(str).str.strip(),
        COL_DATE: pd.to_datetime(raw[2], format="%Y-%m-%d", errors="coerce"),
        COL_OI: pd.to_numeric(raw[7], errors="coerce"),
        COL_NC_LONG: pd.to_numeric(raw[8], errors="coerce"),
        COL_NC_SHORT: pd.to_numeric(raw[9], errors="coerce"),
        COL_C_LONG: pd.to_numeric(raw[11], errors="coerce"),
        COL_C_SHORT: pd.to_numeric(raw[12], errors="coerce"),
    })
    return df.dropna(subset=[COL_DATE])


def _fetch_year(year, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"deacot{year}_filtered.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path, parse_dates=[COL_DATE])

    url = HISTORY_ZIP_URL.format(year=year)
    resp = requests.get(url, timeout=60)
    if resp.status_code != 200:
        print(f"    [!] No CFTC archive for {year} yet ({resp.status_code}) -- skipping.")
        return pd.DataFrame()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        txt_name = next(n for n in zf.namelist() if n.lower().endswith(".txt"))
        text = zf.read(txt_name).decode("utf-8", errors="replace")

    parsed = _parse_legacy_txt(text)
    parsed = parsed[parsed[COL_NAMES].isin(WATCHLIST.values())].copy()
    parsed.to_csv(cache_path, index=False)
    return parsed


def fetch_and_update(csv_path, start_year=DEFAULT_START_YEAR):
    csv_path = Path(csv_path)
    cache_dir = csv_path.parent / "_cot_year_cache"
    current_year = pd.Timestamp.utcnow().year

    frames = []
    for year in range(start_year, current_year):
        print(f"    [i] Loading CFTC COT {year} (cached after first fetch)...")
        frames.append(_fetch_year(year, cache_dir))

    print(f"    [i] Fetching CFTC COT {current_year} (live, always re-fetched)...")
    resp = requests.get(CURRENT_YEAR_TXT_URL, timeout=60)
    resp.raise_for_status()
    live = _parse_legacy_txt(resp.text)
    live = live[live[COL_NAMES].isin(WATCHLIST.values())].copy()
    frames.append(live)

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=[COL_NAMES, COL_DATE], keep="last"
    )
    if combined.empty:
        print(f"    [!] No CFTC COT rows matched the watchlist -- nothing written.")
        return 0

    name_to_symbol = {v: k for k, v in WATCHLIST.items()}
    combined["symbol"] = combined[COL_NAMES].map(name_to_symbol)
    combined["noncomm_net"] = combined[COL_NC_LONG] - combined[COL_NC_SHORT]
    combined["noncomm_net_pct_oi"] = (combined["noncomm_net"] / combined[COL_OI].replace(0, pd.NA)) * 100
    combined["comm_net"] = combined[COL_C_LONG] - combined[COL_C_SHORT]
    combined = combined.rename(columns={COL_DATE: "timestamp"})
    combined["event_id"] = combined["symbol"] + "_" + combined["timestamp"].dt.strftime("%Y%m%d")
    combined["source"] = "cftc_cot_legacy_futures"

    keep = ["event_id", "timestamp", "symbol", "open_interest_all", "noncomm_long", "noncomm_short",
            "noncomm_net", "noncomm_net_pct_oi", "comm_net", "source"]
    combined = combined[keep].sort_values(["symbol", "timestamp"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(csv_path, index=False)

    print(f"    [OK] CFTC COT: {len(combined)} weekly report(s) across {len(WATCHLIST)} instrument(s), "
          f"{start_year} -> {current_year} -> {csv_path.name}")
    return len(combined)


if __name__ == "__main__":
    fetch_and_update(Path(__file__).resolve().parents[4] / "data" / "alt_data" / "cot_events.csv")
