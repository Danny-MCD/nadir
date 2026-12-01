"""
Triangular correlation scan: EURUSD / EURGBP / GBPUSD, run at the user's
request 2026-08-11 ("look at 3 pairs in unison... to see how if one changes
it might signal a shift in another so the correlation could be traded").

These three pairs aren't just "correlated" -- they're linked by an almost-
exact algebraic identity: EURGBP = EURUSD / GBPUSD (in log space,
log(EURGBP) = log(EURUSD) - log(GBPUSD)), because EUR/GBP is just the
EUR/USD and GBP/USD legs netted against each other. That identity is what
makes this triple genuinely different from an arbitrary "correlated pair"
like [[RelativeValueManager.mq5]]'s EURUSD:GBPUSD spread trade -- any gap
between the three quoted prices and their implied cross-rate is a real,
measurable mispricing, not just a statistical relationship that might hold
by coincidence. Three separate, concrete questions, each with its own
honest pass/fail bar (same discipline as every other scan in this file):

  1) HOW TIGHT IS THE IDENTITY IN PRACTICE? This broker quotes all three
     pairs independently (separate order books, separate market-maker
     pricing), so the identity isn't enforced tick-by-tick the way it
     would be on a true ECN with triangular arbitrage bots active on it.
     Measure the actual misalignment (implied EURGBP from EURUSD/GBPUSD,
     vs. the quoted EURGBP) in pips, on M1 closes.

  2) DOES MISALIGNMENT MEAN-REVERT (a tradeable spread)? If EURGBP is
     quoted "too cheap" relative to what EURUSD/GBPUSD imply, does EURGBP
     (or either of the other two legs) subsequently move to close the
     gap? Tested at 1/5/15-minute forward horizons, against all three
     legs (not just EURGBP), so if a correction shows up it's clear WHICH
     pair actually does the correcting -- that's the pair worth trading.

  3) IS THERE A LEAD-LAG ECHO BEYOND THE IDENTITY (does one pair's move
     happen first)? Same cross-correlation-of-returns method as
     intermarket_leadlag_scan.py (EURUSD vs. this broker's DXY proxy,
     null result), applied pairwise to all three legs at M1 and 5-min
     resolution.

Real 10-year M1 history for all three pairs already exists in the shared
Data Library (raw/majors/{SYMBOL}/*.csv, same tab-separated MT5-export
format every other scan in this file reads) -- sliced to the most recent
2 years for runtime, same precedent as weekday_hour_seasonality_scan.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

MIN_SAMPLE_BIN = 200          # floor for any binned/grouped forward-return stat
MISALIGN_BINS = 5             # quintiles of misalignment for the mean-reversion check
FORWARD_HORIZONS_MIN = (1, 5, 15)
LAGS_M1 = range(-10, 11)
LAGS_5M = range(-6, 7)
YEARS_BACK = 2
SYMBOLS = ("EURUSD", "GBPUSD", "EURGBP")


def load_m1_close_spread(symbol):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from utils.local_settings import find_data_library_root
    root = find_data_library_root()
    files = sorted((root / "raw" / "majors" / symbol).glob(f"{symbol}_M1_*.csv"))
    path = files[-1]
    print(f"    [i] Loading {symbol} <- {path.name} ({path.stat().st_size / 1e6:.0f} MB)...")
    raw = pd.read_csv(
        path, sep="\t",
        names=["date", "time", "open", "high", "low", "close", "tickvol", "vol", "spread"],
        header=0, usecols=["date", "time", "close", "spread"],
    )
    raw["datetime"] = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M:%S")
    raw = raw.set_index("datetime").sort_index()
    return raw[["close", "spread"]]


def t_stat(corr, n):
    if n < 3 or abs(corr) >= 1:
        return np.nan
    return corr * np.sqrt(n - 2) / np.sqrt(1 - corr ** 2)


def cross_correlation(a, b, lags):
    """corr(a_t, b_{t+lag}) -- negative lag means b leads a, positive means a leads b."""
    return {lag: round(a.corr(b.shift(lag)), 4) for lag in lags}


def main():
    print("=== Loading EURUSD / GBPUSD / EURGBP M1 history ===")
    frames = {}
    spreads = {}
    for sym in SYMBOLS:
        df = load_m1_close_spread(sym)
        cutoff = df.index.max() - pd.DateOffset(years=YEARS_BACK)
        df = df[df.index >= cutoff]
        frames[sym] = df["close"]
        spreads[sym] = df["spread"]

    prices = pd.concat({sym: frames[sym] for sym in SYMBOLS}, axis=1).dropna()
    print(f"Aligned M1 bars (last {YEARS_BACK}yr, all 3 pairs quoted): {len(prices)}")

    print("\n=== Typical spread (points, from this broker's own historical quotes) ===")
    for sym in SYMBOLS:
        s = spreads[sym].reindex(prices.index).dropna()
        print(f"  {sym}: median {s.median():.1f} pts, p90 {s.quantile(0.9):.1f} pts")

    # ------------------------------------------------------------------
    # Q1: how tight is the triangular identity in practice?
    # log(EURGBP) should equal log(EURUSD) - log(GBPUSD); express the gap
    # in EURGBP pips (EURGBP quotes to 4dp like EURUSD, so 1 pip = 1e-4).
    # ------------------------------------------------------------------
    log_eur = np.log(prices["EURUSD"])
    log_gbp = np.log(prices["GBPUSD"])
    log_eurgbp = np.log(prices["EURGBP"])
    implied_eurgbp_log = log_eur - log_gbp
    misalign_pips = (implied_eurgbp_log - log_eurgbp) * 10000

    print("\n=== Q1: triangular misalignment (implied EURGBP vs. quoted EURGBP, in pips) ===")
    print(misalign_pips.describe().to_string())
    print(f"abs(misalignment) > 1 pip: {(misalign_pips.abs() > 1).mean() * 100:.2f}% of bars")
    print(f"abs(misalignment) > 3 pip: {(misalign_pips.abs() > 3).mean() * 100:.2f}% of bars")

    # ------------------------------------------------------------------
    # Q2: does misalignment predict a corrective move, and in which leg?
    # ------------------------------------------------------------------
    print("\n=== Q2: does misalignment predict a corrective move (mean reversion)? ===")
    print("Positive misalignment = EURGBP quoted CHEAP vs. implied -- a real correction would")
    print("show up as a POSITIVE subsequent return in whichever leg does the correcting.\n")

    rows = []
    for horizon in FORWARD_HORIZONS_MIN:
        for leg, log_px in (("EURUSD", log_eur), ("GBPUSD", log_gbp), ("EURGBP", log_eurgbp)):
            fwd_ret_pct = (log_px.shift(-horizon) - log_px) * 100
            sub = pd.concat([misalign_pips.rename("misalign"), fwd_ret_pct.rename("fwd")], axis=1).dropna()
            n = len(sub)
            if n < MIN_SAMPLE_BIN:
                continue
            corr = sub["misalign"].corr(sub["fwd"])
            rows.append({
                "horizon_min": horizon, "leg": leg, "n": n,
                "corr": round(corr, 4), "t_stat": round(t_stat(corr, n), 2),
            })
    corr_df = pd.DataFrame(rows)
    print(corr_df.to_string(index=False))
    print("\n(|t|>~2 is the usual significance bar; EURGBP correcting DOWN when misalignment is")
    print("positive would show as a NEGATIVE corr for the EURGBP row -- i.e. EURGBP's own quote")
    print("catching up to the implied rate.)")

    print("\nQuintile breakdown (EURGBP forward return by misalignment quintile, 5-min horizon):")
    fwd5_eurgbp = (log_eurgbp.shift(-5) - log_eurgbp) * 100
    q = pd.concat([misalign_pips.rename("misalign"), fwd5_eurgbp.rename("fwd5")], axis=1).dropna()
    q["bin"] = pd.qcut(q["misalign"], MISALIGN_BINS, duplicates="drop")
    summary = q.groupby("bin", observed=True)["fwd5"].agg(["mean", "count"])
    print(summary.to_string())

    # ------------------------------------------------------------------
    # Q3: lead-lag echo beyond the instantaneous identity, pairwise.
    # ------------------------------------------------------------------
    print("\n=== Q3: lead-lag echo between returns (M1) ===")
    rets_1m = {sym: prices[sym].pct_change() for sym in SYMBOLS}
    pairs = [("EURUSD", "GBPUSD"), ("EURUSD", "EURGBP"), ("GBPUSD", "EURGBP")]
    for a, b in pairs:
        print(f"\n  {a} vs {b} -- contemporaneous corr: {rets_1m[a].corr(rets_1m[b]):.4f}")
        print(f"  lags (negative = {b} leads {a}, positive = {a} leads {b}):")
        cc = cross_correlation(rets_1m[a], rets_1m[b], LAGS_M1)
        print("   " + ", ".join(f"{lag:+d}:{c}" for lag, c in cc.items()))

    print("\n=== Q3b: same check on 5-min bars ===")
    prices5 = prices.resample("5min").last().dropna()
    rets_5m = {sym: prices5[sym].pct_change() for sym in SYMBOLS}
    for a, b in pairs:
        print(f"\n  {a} vs {b} -- contemporaneous corr: {rets_5m[a].corr(rets_5m[b]):.4f}")
        cc = cross_correlation(rets_5m[a], rets_5m[b], LAGS_5M)
        print("   " + ", ".join(f"{lag:+d}:{c}" for lag, c in cc.items()))

    out_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Summary stats only, not the full 681K-row per-bar series -- matches this directory's
    # existing convention (every other scan here writes a compact ranked/summary table, not
    # a raw dump of every bar).
    misalign_summary = misalign_pips.describe().to_frame("misalign_pips")
    misalign_summary.to_csv(out_dir / "triangular_misalignment_summary.csv")
    corr_df.to_csv(out_dir / "triangular_misalignment_forward_return_corr.csv", index=False)
    summary.to_csv(out_dir / "triangular_misalignment_quintile_breakdown.csv")
    print(f"\n[OK] Written -> {out_dir / 'triangular_misalignment_summary.csv'}, "
          f"triangular_misalignment_forward_return_corr.csv, and triangular_misalignment_quintile_breakdown.csv")


if __name__ == "__main__":
    main()
