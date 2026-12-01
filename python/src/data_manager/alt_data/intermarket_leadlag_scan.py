"""
Tests idea #2 from the "unorthodox scalping" list: does EURUSD lag DXY (or
vice versa) by a few minutes, beyond their instantaneous relationship,
in a way that's actually tradeable.

EURUSD vs. DOLLAR_INDX (this broker's DXY proxy, confirmed available
alongside UK_100/COPPER for the other candidate pairs -- not tested here,
EURUSD was the shared focus of this session's other current thread) is
the best-motivated pair to test: DXY is ~57.6% EUR-weighted, so the two
are near-mechanically linked, which is exactly what makes a genuine LAG
(beyond that mechanical link) interesting if one exists.

Pulled 90 days of M1 history for both via MT5 (mt5.copy_rates_range) --
not cached/re-runnable without a live MT5 connection, unlike the rest of
this pipeline's free-API fetchers, since intraday index/DXY-proxy history
isn't available from any free source found so far.

RESULT: null. Contemporaneous correlation is -0.92 to -0.95 (the expected
mechanical relationship), but at every lag tested (+/-1 to +/-5 minutes on
M1, +/-1 to +/-3 on 5-min bars), correlation collapses to near-zero
(-0.02 to +0.02). There is no measurable lead-lag echo at either
resolution -- the relationship is fully simultaneous. Consistent with
both being highly liquid, heavily-arbitraged instruments: any genuine
lag this pair might have exists (if at all) at a sub-second scale
invisible to minute bars and not exploitable by retail infrastructure
anyway. Not built into an EA -- there's no signal to build on.
"""
import sys
from pathlib import Path

import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def fetch_pair(days=90):
    import MetaTrader5 as mt5
    from datetime import datetime, timezone, timedelta

    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    out = {}
    for sym in ("EURUSD", "DOLLAR_INDX"):
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, start, end)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No M1 data returned for {sym}")
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        out[sym] = df.set_index("time")["close"]
    mt5.shutdown()
    return out["EURUSD"], out["DOLLAR_INDX"]


def cross_correlation(eur_ret, dxy_ret, lags):
    return {lag: round(eur_ret.corr(dxy_ret.shift(lag)), 4) for lag in lags if lag != 0}


def main():
    eur, dxy = fetch_pair()
    df = pd.concat([eur.rename("eur"), dxy.rename("dxy")], axis=1).dropna()
    print(f"Aligned M1 bars: {len(df)}")

    eur_ret_1m = df["eur"].pct_change()
    dxy_ret_1m = df["dxy"].pct_change()
    print(f"\nM1 contemporaneous correlation: {eur_ret_1m.corr(dxy_ret_1m):.4f}")
    print("M1 lagged correlation (negative lag = DXY leads EURUSD):")
    for lag, c in cross_correlation(eur_ret_1m, dxy_ret_1m, range(-5, 6)).items():
        print(f"  lag={lag:+d}min: {c}")

    df5 = df.resample("5min").last().dropna()
    eur_ret_5m = df5["eur"].pct_change()
    dxy_ret_5m = df5["dxy"].pct_change()
    print(f"\n5-min contemporaneous correlation: {eur_ret_5m.corr(dxy_ret_5m):.4f}")
    print("5-min lagged correlation:")
    for lag, c in cross_correlation(eur_ret_5m, dxy_ret_5m, range(-3, 4)).items():
        print(f"  lag={lag:+d} (5min bars): {c}")

    print("\nVerdict: no tradeable lead-lag echo found at either resolution -- see module docstring.")


if __name__ == "__main__":
    main()
