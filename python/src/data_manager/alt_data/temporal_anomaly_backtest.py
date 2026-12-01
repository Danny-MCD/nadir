"""
Cost-aware trade simulation for the temporal micro-anomalies screened in
microstructure_pattern_scanner.py, following up on a diagnosis that split
the two strongest candidates into very different verdicts:

  - "Hour 21 (UTC)" (raw t=27.24, the scanner's single strongest result):
    DISCARDED. Checking the raw M1 history directly showed this broker
    has a genuine ~60min DATA GAP starting most days around 20:xx-21:xx
    UTC (1,679 of 2,732 total gaps >20min in the whole 9.5-year history
    start in hours 20-21 -- the daily rollover pause) -- not thin
    liquidity, a fully closed market. The "hour 21" forward-return stat
    was measuring the post-gap resumption jump, which cannot be traded:
    there's no liquidity to enter a position into a closed market, and by
    the time it reopens the jump has already happened. Not backtested
    here for that reason -- it isn't a strategy, it's an artifact.
  - "Hour 3 (UTC)" (raw t=-19.10, second strongest): kept. The same gap
    check found only 1 gap in ALL of history starts in hour 3 -- this is
    genuinely thin (1-6 ticks/min vs. 40-160+/min in active hours) but
    OPEN, tradeable liquidity, the normal Asian-session overnight lull,
    not a data artifact. Backtested for real below.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from microstructure_pattern_scanner import load_m1

STARTING_EQUITY = 10_000.0
POSITION_FRACTION = 0.25
ROUND_TRIP_COST_PCT_THIN = 0.03   # GOLD spread WIDENS in thin liquidity -- modeled higher than a
ROUND_TRIP_COST_PCT_NORMAL = 0.015  # normal-hours assumption, both conservative but distinct on purpose
HOLD_MINUTES = 30


def simulate_hour_short(df, hour, cost_pct, hold_minutes=HOLD_MINUTES):
    """SHORT once per day at the FIRST available bar in `hour` (UTC),
    hold hold_minutes, exit. Bug fixed here before this ran the first
    time: naively filtering df.index.hour == hour selects EVERY minute
    inside that hour (60 entries/day, massively overlapping with the
    30min hold), not one daily entry -- that produced a nonsensical
    -99.91% "return" purely from compounding 100,000+ overlapping stakes
    against the same equity path, not from the underlying edge being bad.
    One entry per calendar day, at the hour's first bar, matches how
    every other backtest in this pipeline treats a "daily" pattern."""
    entries = df[df.index.hour == hour].groupby(df[df.index.hour == hour].index.date).head(1)
    closes = df["close"]

    equity = STARTING_EQUITY
    peak = STARTING_EQUITY
    max_dd = 0.0
    trades = []

    for ts in entries.index:
        exit_ts = ts + pd.Timedelta(minutes=hold_minutes)
        if exit_ts not in closes.index:
            continue  # falls in a gap or past the end of history
        entry_price = closes.loc[ts]
        exit_price = closes.loc[exit_ts]
        raw_pct = (entry_price - exit_price) / entry_price * 100  # SHORT: profit when price falls
        net_pct = raw_pct - cost_pct

        stake = equity * POSITION_FRACTION
        pnl = stake * (net_pct / 100)
        equity += pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak * 100)

        trades.append({"entry": ts, "net_pct": net_pct})

    trades_df = pd.DataFrame(trades)
    return trades_df, equity, max_dd


def main():
    raw = load_m1()

    print("=== Hour 21 UTC: SKIPPED -- confirmed data-gap artifact, not a tradeable pattern (see module docstring) ===")
    print()

    print("=== Hour 3 UTC SHORT, 30min hold -- real thin-liquidity window, backtested with real costs ===")
    for label, cost in (("thin-liquidity cost assumption (0.03% RT)", ROUND_TRIP_COST_PCT_THIN),
                        ("normal-hours cost assumption (0.015% RT, optimistic for this window)", ROUND_TRIP_COST_PCT_NORMAL)):
        trades_df, final_equity, max_dd = simulate_hour_short(raw, 3, cost)
        total_return = (final_equity - STARTING_EQUITY) / STARTING_EQUITY * 100
        win_rate = (trades_df["net_pct"] > 0).mean()
        print(f"-- {label} --")
        print(f"   trades: {len(trades_df)} | win rate: {win_rate:.1%} | avg net %/trade: {trades_df['net_pct'].mean():.4f}%")
        print(f"   account return: {total_return:+.2f}% | max drawdown: {max_dd:.2f}%")
        print()

    # Half-split robustness check on the realistic (thin-liquidity cost) run
    trades_df, _, _ = simulate_hour_short(raw, 3, ROUND_TRIP_COST_PCT_THIN)
    mid = len(trades_df) // 2
    first, second = trades_df.iloc[:mid], trades_df.iloc[mid:]
    print(f"Robustness (thin-liquidity cost, split by trade sequence): "
          f"first half avg {first['net_pct'].mean():.4f}% (win {  (first['net_pct']>0).mean():.1%}) | "
          f"second half avg {second['net_pct'].mean():.4f}% (win {(second['net_pct']>0).mean():.1%})")


if __name__ == "__main__":
    main()
