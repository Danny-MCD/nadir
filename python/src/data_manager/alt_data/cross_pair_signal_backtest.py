"""
Cross-pair signal sourcing test, run at the user's request 2026-08-11
immediately after ema_cross_trend_backtest.py's optimization sweep: "run
the test again on eurusd but take the signals from eurgbp and gbpusd and
see what happens to that small percentage profit."

This is the direct, economically-concrete follow-up to
indicator_signal_leadlag_scan.py's earlier finding (real cross-pair
EMA-cross co-occurrence, but no tradeable early-entry edge, and a pair's
own cross was an equal-or-better predictor of its own forward return than
a correlated pair's cross was) -- here the test is simpler and more
direct: keep the traded instrument, its own ATR-based stop/target, its own
spread cost, and its own position sizing fixed on EURUSD (the recommended
"2x SL / 2.5x TP" bracket from that sweep), and swap ONLY which pair's
EMA9/21-cross + trend-filter signal GATES the entry. If cross-pair signals
add real information, EURUSD's edge should improve when sourced from a
correlated pair's earlier-forming cross. If they don't, it should look the
same or worse.

EURUSD is positively correlated with BOTH candidate source pairs
(EURUSD:GBPUSD +0.76, EURUSD:EURGBP +0.37, per
triangular_correlation_scan.py) so a bullish signal on either source pair
maps directly to a LONG EURUSD trade -- no sign flip needed (unlike
GBPUSD:EURGBP, which is negatively correlated and isn't used as a source
here).

Reuses ema_cross_trend_backtest.py's simulate()/summarize()/compute_atr()
and constants unmodified -- the exit/sizing mechanics don't change, only
WHERE the entry signal boolean arrays come from.
"""
import sys
from pathlib import Path

import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ema_cross_trend_backtest import (  # noqa: E402
    simulate, summarize, compute_atr,
    EMA_FAST, EMA_SLOW, TREND_EMA_FAST, TREND_EMA_SLOW, ATR_PERIOD, YEARS_BACK,
)

TRADED_SYMBOL = "EURUSD"
SOURCE_SYMBOLS = ("EURUSD", "EURGBP", "GBPUSD")  # EURUSD included as the same-bar-set baseline/sanity check
SL_MULT, TP_RATIO = 2.0, 2.5  # the recommended "basic figures" from ema_cross_trend_backtest.py's sweep


def load_m1_ohlc(symbol):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from utils.local_settings import find_data_library_root
    root = find_data_library_root()
    files = sorted((root / "raw" / "majors" / symbol).glob(f"{symbol}_M1_*.csv"))
    path = files[-1]
    print(f"    [i] Loading {symbol} <- {path.name} ({path.stat().st_size / 1e6:.0f} MB)...")
    raw = pd.read_csv(
        path, sep="\t",
        names=["date", "time", "open", "high", "low", "close", "tickvol", "vol", "spread"],
        header=0, usecols=["date", "time", "open", "high", "low", "close"],
    )
    raw["datetime"] = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M:%S")
    raw = raw.set_index("datetime").sort_index()
    return raw[["open", "high", "low", "close"]]


def compute_signals(close):
    ema_fast = close.ewm(span=EMA_FAST, adjust=False).mean()
    ema_slow = close.ewm(span=EMA_SLOW, adjust=False).mean()
    trend_fast = close.ewm(span=TREND_EMA_FAST, adjust=False).mean()
    trend_slow = close.ewm(span=TREND_EMA_SLOW, adjust=False).mean()
    diff = ema_fast - ema_slow
    prev_diff = diff.shift(1)
    cross_bull = ((prev_diff <= 0) & (diff > 0)).fillna(False)
    cross_bear = ((prev_diff >= 0) & (diff < 0)).fillna(False)
    trend_up = (trend_fast > trend_slow) & (close > trend_fast)
    trend_down = (trend_fast < trend_slow) & (close < trend_fast)
    return (cross_bull & trend_up), (cross_bear & trend_down)


def main():
    print("=== Loading EURUSD / EURGBP / GBPUSD M1 OHLC ===")
    frames = {}
    for sym in SOURCE_SYMBOLS:
        df = load_m1_ohlc(sym)
        cutoff = df.index.max() - pd.DateOffset(years=YEARS_BACK)
        frames[sym] = df[df.index >= cutoff]

    aligned = pd.concat(frames, axis=1).dropna()
    aligned.columns = [f"{sym}_{col}" for sym, col in aligned.columns]
    print(f"Aligned M1 bars (all 3 pairs quoted simultaneously): {len(aligned)}")
    print("(Note: this is the 3-pair INTERSECTION of available bars -- slightly fewer than the pure")
    print(" single-symbol EURUSD backtest used, so the EURUSD-own-signal row below is a fresh, exact")
    print(" apples-to-apples baseline on THIS bar set, not a re-print of the earlier +1.63% figure.)")

    traded_o = aligned[f"{TRADED_SYMBOL}_open"].values
    traded_h = aligned[f"{TRADED_SYMBOL}_high"].values
    traded_l = aligned[f"{TRADED_SYMBOL}_low"].values
    traded_c = aligned[f"{TRADED_SYMBOL}_close"].values
    traded_atr = compute_atr(aligned[f"{TRADED_SYMBOL}_high"], aligned[f"{TRADED_SYMBOL}_low"],
                              aligned[f"{TRADED_SYMBOL}_close"], ATR_PERIOD).values
    times = aligned.index.values
    n = len(aligned)

    print("\n=== Computing EMA9/21 + trend-filter signals per source symbol ===")
    signals = {}
    for sym in SOURCE_SYMBOLS:
        sig_long, sig_short = compute_signals(aligned[f"{sym}_close"])
        signals[sym] = (sig_long.values, sig_short.values)
        print(f"  {sym}: {int(sig_long.sum())} bull, {int(sig_short.sum())} bear tradeable signals")

    print(f"\n=== Trading EURUSD (SL {SL_MULT}x ATR floored at 25 pips, TP {TP_RATIO}x realized SL), "
          f"signal source varied ===")
    results = []
    trades_by_source = {}
    for sym in SOURCE_SYMBOLS:
        sig_long, sig_short = signals[sym]
        label = (f"Signal from {sym} (own signal, baseline)" if sym == TRADED_SYMBOL
                  else f"Signal from {sym} -> trade EURUSD")
        trades_df, eq_curve, final_eq = simulate(
            traded_o, traded_h, traded_l, traded_c, traded_atr, sig_long, sig_short, times, n,
            mode="bracket", sl_mult=SL_MULT, tp_ratio=TP_RATIO,
        )
        row = summarize(label, trades_df, eq_curve, final_eq)
        row["signal_source"] = sym
        results.append(row)
        trades_by_source[sym] = trades_df
        if not trades_df.empty:
            mid = len(trades_df) // 2
            fh, sh = trades_df.iloc[:mid], trades_df.iloc[mid:]
            print(f"  {label}: n={len(trades_df)}, net_return={row['net_return_pct']:+.2f}%, "
                  f"1st-half net pips {fh['pips'].sum():+.1f}, 2nd-half net pips {sh['pips'].sum():+.1f}")

    results_df = pd.DataFrame(results)
    display_cols = ["label", "n_trades", "win_rate_pct", "profit_factor", "net_return_pct",
                     "net_pips", "max_drawdown_pct", "avg_win_pips", "avg_loss_pips"]
    print("\n=== RESULTS: EURUSD trades, signal source varied ===")
    print(results_df[display_cols].to_string(index=False))

    out_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "cross_pair_signal_backtest_summary.csv", index=False)
    print(f"\n[OK] Written -> {out_dir / 'cross_pair_signal_backtest_summary.csv'}")


if __name__ == "__main__":
    main()
