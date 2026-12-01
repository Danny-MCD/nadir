"""
Loads daily commodity price series for the alt-data event correlator, from
two different free sources depending on what's already available:

  - GOLD: resampled down from the M1 tick history already in the shared
    DAI-DataLibrary (raw/metals/GOLD/*.csv, MT5 export format). The daily
    resample is cached alongside it (small file) so a 145MB+ M1 file isn't
    re-parsed on every run.
  - CRUDEOIL: no raw history exists in the library yet (only FX majors,
    metals, crypto), and pulling 19 months of MT5 tick history just for a
    daily close is overkill anyway. Uses FRED's DCOILWTICO series instead
    (WTI spot price, daily, free CSV export, no API key, back to 1986) --
    genuinely free, no signup wall, and a more standard reference price for
    oil than one broker's CFD feed. Cached into the library under
    raw/energy/CRUDEOIL/ the same way GOLD's M1 data lives under
    raw/metals/GOLD/, so it's available to every machine that syncs the
    library, not just whichever one first ran this fetcher.

Both loaders return a DataFrame indexed by date (UTC, midnight) with at
least a `close` column -- that's all event_price_correlator.py needs to
compute a price move around an event date.
"""
import sys
from pathlib import Path

import pandas as pd
import requests

# Windows consoles often report cp1252 rather than UTF-8 even under
# PowerShell/VS Code -- reconfigure so the unicode symbols this module
# prints can't crash it (same fix as nadir_orchestrator.py).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.local_settings import find_data_library_root

FRED_CRUDEOIL_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO"


def _library_root():
    root = find_data_library_root()
    if root is None:
        raise FileNotFoundError(
            "Couldn't locate the shared DAI-DataLibrary folder (checked ../DAI-DataLibrary "
            "and ~/OneDrive*/DAI-DataLibrary). Commodity price loading needs it."
        )
    return root


def load_gold_daily(force_rebuild=False):
    """Daily OHLC for GOLD, resampled from the library's M1 history.
    Caches the resample next to the source file so repeat runs are fast."""
    gold_dir = _library_root() / "raw" / "metals" / "GOLD"
    m1_files = sorted(gold_dir.glob("GOLD_M1_*.csv"))
    if not m1_files:
        raise FileNotFoundError(f"No GOLD_M1_*.csv found under {gold_dir}")
    m1_path = m1_files[-1]  # most recent export if more than one exists
    cache_path = gold_dir / "GOLD_daily_cache.csv"

    if cache_path.exists() and not force_rebuild:
        cached_mtime = cache_path.stat().st_mtime
        source_mtime = m1_path.stat().st_mtime
        if cached_mtime >= source_mtime:
            df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
            return df

    print(f"    [i] Resampling {m1_path.name} to daily (cache miss/stale) -- this reads a large file, one-time cost...")
    raw = pd.read_csv(
        m1_path, sep="\t",
        names=["date", "time", "open", "high", "low", "close", "tickvol", "vol", "spread"],
        header=0,
    )
    raw["datetime"] = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M:%S")
    raw = raw.set_index("datetime")
    daily = raw.resample("D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "tickvol": "sum"})
    daily = daily.dropna(subset=["close"])
    daily.index.name = "date"
    daily.to_csv(cache_path)
    print(f"    [✔] GOLD daily cache written: {cache_path} ({len(daily)} days, {daily.index.min().date()} -> {daily.index.max().date()})")
    return daily


def load_crude_oil_daily(force_refresh=False):
    """Daily WTI spot close from FRED (DCOILWTICO), cached into the shared
    library under raw/energy/CRUDEOIL/ so every machine benefits from one
    fetch, refreshed on request rather than every run (FRED updates once a
    day at most, no reason to hit it every scan interval)."""
    energy_dir = _library_root() / "raw" / "energy" / "CRUDEOIL"
    energy_dir.mkdir(parents=True, exist_ok=True)
    cache_path = energy_dir / "CRUDEOIL_FRED_daily.csv"

    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
        return df

    print("    [i] Fetching WTI daily series from FRED (DCOILWTICO)...")
    resp = requests.get(FRED_CRUDEOIL_URL, timeout=30)
    resp.raise_for_status()
    from io import StringIO
    raw = pd.read_csv(StringIO(resp.text))
    raw.columns = ["date", "close"]
    raw["date"] = pd.to_datetime(raw["date"])
    raw["close"] = pd.to_numeric(raw["close"], errors="coerce")  # FRED uses "." for missing days
    raw = raw.dropna(subset=["close"]).set_index("date")
    raw.to_csv(cache_path)
    print(f"    [✔] CrudeOIL (WTI/FRED) daily cache written: {cache_path} ({len(raw)} days, {raw.index.min().date()} -> {raw.index.max().date()})")
    return raw


def load_mt5_daily(mt5_symbol, cache_name, start_year=2010, force_refresh=False):
    """Daily close for any MT5 broker symbol, pulled live via the
    MetaTrader5 API and cached into the shared library under
    raw/energy/<cache_name>/ -- same refresh-on-request convention as
    load_crude_oil_daily. Added for the European weather->energy work:
    unlike GOLD (pre-existing M1 export) or CRUDEOIL (FRED has no
    European equivalent), the natural free source for a specific
    tradeable European utility/energy stock or index IS the broker's
    own price history -- this also guarantees the backtest runs against
    the EXACT instrument that would actually be traded, not a third-
    party proxy with its own basis risk. Read-only (never places an
    order); does briefly launch/use the local MT5 terminal via the
    Python API, same as every other live MT5 check in this project."""
    energy_dir = _library_root() / "raw" / "energy" / cache_name
    energy_dir.mkdir(parents=True, exist_ok=True)
    cache_path = energy_dir / f"{cache_name}_MT5_daily.csv"

    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
        return df

    import MetaTrader5 as mt5
    from datetime import datetime, timezone
    print(f"    [i] Fetching {mt5_symbol} daily history live from MT5...")
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    mt5.symbol_select(mt5_symbol, True)
    rates = mt5.copy_rates_range(mt5_symbol, mt5.TIMEFRAME_D1,
                                  datetime(start_year, 1, 1, tzinfo=timezone.utc),
                                  datetime.now(timezone.utc))
    mt5.shutdown()
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No daily history returned for {mt5_symbol}")

    df = pd.DataFrame(rates)
    df["date"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("date")[["open", "high", "low", "close", "tick_volume"]]
    df.to_csv(cache_path)
    print(f"    [OK] {cache_name} ({mt5_symbol}) daily cache written: {cache_path} "
          f"({len(df)} days, {df.index.min().date()} -> {df.index.max().date()})")
    return df


# European weather->energy candidates -- see europe_weather_fetcher.py's header for why these
# specific instruments (real generation/gas-exposed utilities and majors, not just an index proxy,
# each confirmed via a live MT5 history check to have real, dense daily coverage -- some short
# histories seen in that check, e.g. UK_100/_SHELL.AS/_TOTAL only from 2022+, were EXCLUDED here
# rather than included with a shorter effective sample, to keep every candidate's window comparable).
def load_enel_it_daily(force_refresh=False):
    """Enel SpA -- Italian utility, large wind/solar generation exposure. Full 2010-2026 history."""
    return load_mt5_daily("_ENEL.IT", "ENEL_IT", force_refresh=force_refresh)


def load_rwe_de_daily(force_refresh=False):
    """RWE AG -- German utility, direct North Sea wind + gas generation exposure (the single most
    directly relevant instrument to the Hamburg_DE weather region). History from 2018-12 only."""
    return load_mt5_daily("_RWE.DE", "RWE_DE", start_year=2018, force_refresh=force_refresh)


def load_engie_fr_daily(force_refresh=False):
    """Engie SA -- French gas distribution + power utility. History from 2019-01 only."""
    return load_mt5_daily("_ENGIE.FR", "ENGIE_FR", start_year=2019, force_refresh=force_refresh)


def load_eni_daily(force_refresh=False):
    """ENI SpA -- Italian oil & gas major, real exposure to European gas markets. Full 2010-2026 history."""
    return load_mt5_daily("_ENI", "ENI_IT", force_refresh=force_refresh)


def load_bp_daily(force_refresh=False):
    """BP PLC -- UK oil & gas major, real European gas trading exposure. Full 2010-2026 history."""
    return load_mt5_daily("_BP", "BP_UK", force_refresh=force_refresh)


def load_europe_50_daily(force_refresh=False):
    """Euro Stoxx 50 -- broad diversified index, weakest expected signal (most diluted), included
    as the "does this even show up at index level" control. Full 2010-2026 history."""
    return load_mt5_daily("EUROPE_50", "EUROPE_50", force_refresh=force_refresh)


def load_france_40_daily(force_refresh=False):
    """CAC 40 -- French index, moderate utility/energy sector weight. Full 2010-2026 history."""
    return load_mt5_daily("FRANCE_40", "FRANCE_40", force_refresh=force_refresh)


# Geopolitical-shape extension candidates (2026-08-17) -- extending the ONE proven pattern
# (conflict volume -> CrudeOIL) to instruments with a plausible DIRECT economic link to conflict,
# following the user's own suggestion (safe-haven currencies, defense, freight/shipping). Checked
# live for real history depth before inclusion, same discipline as the European energy candidates:
# #GD (General Dynamics) was checked and EXCLUDED -- only 18 daily bars (2025-12 only) on this
# broker, nowhere near enough overlap with GDELT's 2025-01-02+ coverage window. BAE Systems and
# Rheinmetall are arguably a BETTER fit anyway (major NATO-conflict-exposed arms manufacturers,
# not a diversified US industrial conglomerate) and both have real, dense history.
def load_usdchf_daily(force_refresh=False):
    """USDCHF -- CHF is a classic safe-haven currency; a conflict spike should, if the safe-haven
    effect is real and fast enough to trade, show up as USDCHF falling (CHF strengthening)."""
    return load_mt5_daily("USDCHF", "USDCHF", start_year=2010, force_refresh=force_refresh)


def load_usdjpy_daily(force_refresh=False):
    """USDJPY -- the other classic safe-haven currency pair, same reasoning as USDCHF."""
    return load_mt5_daily("USDJPY", "USDJPY", start_year=2010, force_refresh=force_refresh)


def load_eurusd_daily(force_refresh=False):
    """EURUSD -- added for the central-bank-rate-decision catalyst line (2026-08-17): the natural
    instrument to test an ECB decision against, and a genuine Fed-decision cross-check too."""
    return load_mt5_daily("EURUSD", "EURUSD", start_year=2010, force_refresh=force_refresh)


def load_bae_systems_daily(force_refresh=False):
    """BAE Systems -- UK's largest defense contractor, direct revenue exposure to NATO/European
    conflict spending. History from 2025-03 only (checked live)."""
    return load_mt5_daily("_BAESYSTEMS.UK", "BAE_SYSTEMS", start_year=2025, force_refresh=force_refresh)


def load_rheinmetall_daily(force_refresh=False):
    """Rheinmetall AG -- Germany's largest arms/ammunition manufacturer, arguably the single most
    directly conflict-exposed European equity available on this broker (its stock price has
    publicly moved on European conflict escalation before). History from 2025-03 only (checked live)."""
    return load_mt5_daily("_RHEINMETALL.DE", "RHEINMETALL_DE", start_year=2025, force_refresh=force_refresh)


def load_expeditors_daily(force_refresh=False):
    """Expeditors International -- global freight forwarding/logistics company, the closest
    tradeable proxy on this broker to "shipping disruption" exposure (no direct shipping-line CFD
    like Maersk found on this broker's symbol list). Full 2010-2026 history."""
    return load_mt5_daily("#EXPD", "EXPEDITORS", start_year=2010, force_refresh=force_refresh)


COMMODITY_LOADERS = {
    "GOLD": load_gold_daily,
    "CRUDEOIL": load_crude_oil_daily,
    "ENEL_IT": load_enel_it_daily,
    "RWE_DE": load_rwe_de_daily,
    "ENGIE_FR": load_engie_fr_daily,
    "ENI_IT": load_eni_daily,
    "BP_UK": load_bp_daily,
    "EUROPE_50": load_europe_50_daily,
    "FRANCE_40": load_france_40_daily,
    "USDCHF": load_usdchf_daily,
    "USDJPY": load_usdjpy_daily,
    "EURUSD": load_eurusd_daily,
    "BAE_SYSTEMS": load_bae_systems_daily,
    "RHEINMETALL_DE": load_rheinmetall_daily,
    "EXPEDITORS": load_expeditors_daily,
}


def load_all(force_refresh=False):
    return {name: loader(force_refresh) for name, loader in COMMODITY_LOADERS.items()}


if __name__ == "__main__":
    for name, df in load_all().items():
        print(f"{name}: {len(df)} rows, {df.index.min().date()} -> {df.index.max().date()}")
        print(df.tail(3))
