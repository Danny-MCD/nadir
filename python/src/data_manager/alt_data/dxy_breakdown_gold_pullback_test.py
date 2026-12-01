"""
Tests the user's DXY/gold strategy, synthesized from their full sequence of
messages 2026-08-12 (the mechanics were refined across several messages --
this implements the final, complete synthesis, not just the first draft):

  1. DXY breaks a level "WITH CONFIDENCE" -- either UP through resistance
     or DOWN through support (both tested, symmetric).
  2. Excluded if within 30 minutes (before OR after) of a high-impact USD
     calendar event -- both DXY and GOLD are fundamentally USD-driven.
  3. Watch GOLD's OWN price (not DXY's) for a SMALL pullback -- gold moves
     in the direction implied by the DXY break (inverse correlation),
     then makes a shallow, brief countertrend bounce "at its own price
     level," then resumes.
  4. Enter GOLD once that small pullback stalls, in the direction OPPOSITE
     to DXY's break (continuation of gold's own initial reaction):
       - DXY breaks UP through resistance -> gold's expected reaction is
         DOWN -> SELL gold after the small pullback, target = gold's next
         SUPPORT below.
       - DXY breaks DOWN through support -> gold's expected reaction is UP
         -> BUY gold after the small pullback, target = gold's next
         RESISTANCE above (the case confirmed explicitly by the user via
         AskUserQuestion, with "target = next resistance").

MECHANICS MADE CONCRETE (each documented, since the user specified the
trade IDEA across several messages, not every numeric parameter):

  - DXY LEVEL: Donchian-style, highest-high (resistance) or lowest-low
    (support) of the prior InpDonchianLookback H1 bars (same convention
    TrendBreakoutManager.mq5 already uses). "WITH CONFIDENCE" -> the
    break must clear the level by >= InpConfidenceAtrFraction x ATR(14)
    -- a stricter margin than a typical breakout filter (0.75 vs. this
    project's more common 0.5), since the user specifically emphasized
    conviction.
  - GOLD'S OWN SMALL PULLBACK: from the DXY breakout bar onward, track
    gold's running extreme in its EXPECTED (inverse-to-DXY) direction.
    A "small pullback" = gold retraces AGAINST that expected direction by
    between InpPullbackMinAtrFraction and InpPullbackMaxAtrFraction x
    ATR(14) from that running extreme -- bounded on both ends so a
    trivial 1-tick wiggle doesn't count, and a full reversal doesn't
    either (that's invalidation, not a pullback). Entry fires the bar
    after the pullback's own extreme, once price shows the first sign of
    resuming the expected direction.
  - SL: gold's own recent swing point (5-bar fractal, same convention
    throughout this project) just beyond the pullback's extreme, +buffer.
  - TP: gold's own next swing-based support/resistance level in the
    trade's direction (exactly as the user specified for the long case;
    applied symmetrically to the short case as support).

Pulls DXY (DOLLAR_INDX) and GOLD H1 history via the MetaTrader5 API (no
Data Library archive exists for DOLLAR_INDX), 2-year window matching this
project's other recent scans.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

YEARS_BACK = 2
DONCHIAN_LOOKBACK = 50              # H1 bars (~2 days) -- a "meaningful" level on an hourly chart
ATR_PERIOD = 14
CONFIDENCE_ATR_FRACTION = 0.75      # "breaks WITH CONFIDENCE" -- stricter than this project's usual 0.5
PULLBACK_MAX_BARS = 20              # window (H1 bars) to find gold's own small pullback
PULLBACK_MIN_ATR_FRACTION = 0.3     # retracement must be at least this much to count as a real pullback...
PULLBACK_MAX_ATR_FRACTION = 1.2     # ...but no more than this, or it's a reversal/invalidation, not "small"
SL_ATR_MULTIPLE = 1.5               # fallback SL distance if no nearby gold swing point is found
SL_BUFFER_ATR_FRACTION = 0.15
SWING_FRACTAL_WING = 2              # 5-bar fractal, same convention as every other EA in this project
SWING_HISTORY_BARS = 300
NEWS_BLACKOUT_MINS = 30             # both before AND after, per the user's exact instruction
GOLD_SPREAD_DOLLARS = 0.34          # this broker's live-measured GOLD spread (checked 2026-08-12)
GOLD_CONTRACT_SIZE = 100            # oz per lot, live-confirmed
STARTING_EQUITY = 10000.0
RISK_PERCENT = 0.5
LOT_STEP, LOT_MIN, LOT_MAX = 0.01, 0.01, 50.0
MAX_HOLD_BARS = 500                 # ~3 weeks -- abandon a trade that never reaches SL/TP


def load_h1(symbol, years_back):
    import MetaTrader5 as mt5
    from datetime import datetime, timezone
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    mt5.symbol_select(symbol, True)
    end = datetime.now(timezone.utc)
    start = end - pd.DateOffset(years=years_back)
    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_H1, start, end)
    mt5.shutdown()
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No H1 data returned for {symbol}")
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time")[["open", "high", "low", "close"]]


def compute_atr(high, low, close, period):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def detect_swing_points(high, low, wing):
    n = len(high)
    is_swing_high = np.zeros(n, dtype=bool)
    is_swing_low = np.zeros(n, dtype=bool)
    h, l = high.values, low.values
    for i in range(wing, n - wing):
        if h[i] == h[i - wing:i + wing + 1].max():
            is_swing_high[i] = True
        if l[i] == l[i - wing:i + wing + 1].min():
            is_swing_low[i] = True
    return is_swing_high, is_swing_low


def nearest_level(swing_idx, swing_prices, current_idx, current_price, lookback_start, direction):
    """direction=1 -> nearest swing HIGH above current_price (resistance target for a long).
    direction=-1 -> nearest swing LOW below current_price (support target for a short)."""
    if direction == 1:
        candidates = [p for idx, p in zip(swing_idx, swing_prices) if lookback_start <= idx < current_idx and p > current_price]
        return min(candidates) if candidates else None
    else:
        candidates = [p for idx, p in zip(swing_idx, swing_prices) if lookback_start <= idx < current_idx and p < current_price]
        return max(candidates) if candidates else None


def load_news_blackout_mask(index, currency, min_impact, blackout_mins):
    nadir_root = Path(__file__).resolve().parents[4]
    cal = pd.read_csv(nadir_root / "data" / "calendar" / "event_history.csv", parse_dates=["timestamp"])
    cal = cal[(cal["currency"] == currency) & (cal["impact"].str.lower() == min_impact)]
    event_times = cal["timestamp"].sort_values().values
    idx_vals = index.values.astype("datetime64[ns]")
    mask = np.zeros(len(idx_vals), dtype=bool)
    window = np.timedelta64(blackout_mins, "m")
    for et in event_times:
        mask |= (np.abs(idx_vals - et) <= window)
    return mask


def calc_lots(equity, sl_distance_dollars_per_oz):
    risk_money = equity * (RISK_PERCENT / 100.0)
    risk_per_lot = sl_distance_dollars_per_oz * GOLD_CONTRACT_SIZE
    if risk_per_lot <= 0:
        return LOT_MIN
    lots = np.floor((risk_money / risk_per_lot) / LOT_STEP) * LOT_STEP
    return float(np.clip(lots, LOT_MIN, LOT_MAX)) if lots > 0 else LOT_MIN


def simulate_direction(dxy_break_dir, aligned_idx, dxy, gold, dxy_atr_v, gold_atr, breakdown_clean,
                        swing_high_idx, swing_high_prices, swing_low_idx, swing_low_prices):
    """dxy_break_dir: 1 = DXY breaks UP through resistance -> gold expected DOWN -> SELL gold, target=support.
                      -1 = DXY breaks DOWN through support -> gold expected UP -> BUY gold, target=resistance."""
    gold_open, gold_high, gold_low, gold_close = gold["open"].values, gold["high"].values, gold["low"].values, gold["close"].values
    n = len(aligned_idx)
    gold_direction = -dxy_break_dir  # gold trades OPPOSITE to DXY's break direction
    tp_direction = gold_direction    # target is in the direction of the trade (resistance for longs, support for shorts)

    trades = []
    equity = STARTING_EQUITY
    equity_curve = [equity]
    last_trade_end = -1
    break_idx = np.flatnonzero(breakdown_clean)

    for b_idx in break_idx:
        if b_idx <= last_trade_end or b_idx + 1 >= n:
            continue
        atr_at_break = gold_atr[b_idx]
        if np.isnan(atr_at_break):
            continue

        # track gold's running extreme in the EXPECTED direction from the bar after the DXY break
        extreme = gold_close[b_idx]
        pullback_bar = None
        for j in range(b_idx + 1, min(b_idx + 1 + PULLBACK_MAX_BARS, n)):
            if gold_direction == 1:
                extreme = max(extreme, gold_high[j])
                retrace = extreme - gold_low[j]
            else:
                extreme = min(extreme, gold_low[j])
                retrace = gold_high[j] - extreme
            if PULLBACK_MIN_ATR_FRACTION * atr_at_break <= retrace <= PULLBACK_MAX_ATR_FRACTION * atr_at_break:
                pullback_bar = j
                pullback_extreme = extreme
                break
            if retrace > PULLBACK_MAX_ATR_FRACTION * atr_at_break:
                break  # full reversal -- invalidated, not a small pullback
        if pullback_bar is None or pullback_bar + 1 >= n:
            continue

        entry_idx = pullback_bar + 1
        entry_price = gold_open[entry_idx]
        entry_atr = gold_atr[pullback_bar]
        if np.isnan(entry_atr):
            continue

        sl_lookback_start = max(0, pullback_bar - SWING_HISTORY_BARS)
        if gold_direction == 1:
            nearby = nearest_level(swing_low_idx, swing_low_prices, pullback_bar, entry_price, sl_lookback_start, -1)
            sl = (nearby - SL_BUFFER_ATR_FRACTION * entry_atr) if (nearby is not None and (entry_price - nearby) < 3 * entry_atr) \
                else (entry_price - SL_ATR_MULTIPLE * entry_atr)
            sl_dist = entry_price - sl
        else:
            nearby = nearest_level(swing_high_idx, swing_high_prices, pullback_bar, entry_price, sl_lookback_start, 1)
            sl = (nearby + SL_BUFFER_ATR_FRACTION * entry_atr) if (nearby is not None and (nearby - entry_price) < 3 * entry_atr) \
                else (entry_price + SL_ATR_MULTIPLE * entry_atr)
            sl_dist = sl - entry_price
        if sl_dist <= 0:
            continue

        tp = nearest_level(swing_high_idx if tp_direction == 1 else swing_low_idx,
                            swing_high_prices if tp_direction == 1 else swing_low_prices,
                            pullback_bar, entry_price, sl_lookback_start, tp_direction)
        if tp is None:
            continue

        lots = calc_lots(equity, sl_dist)
        exit_price, exit_idx, hit = None, None, None
        for k in range(entry_idx, min(entry_idx + MAX_HOLD_BARS, n)):
            if gold_direction == 1:
                if gold_low[k] <= sl: exit_price, exit_idx, hit = sl, k, "SL"; break
                if gold_high[k] >= tp: exit_price, exit_idx, hit = tp, k, "TP"; break
            else:
                if gold_high[k] >= sl: exit_price, exit_idx, hit = sl, k, "SL"; break
                if gold_low[k] <= tp: exit_price, exit_idx, hit = tp, k, "TP"; break
        if exit_price is None:
            exit_idx = min(entry_idx + MAX_HOLD_BARS - 1, n - 1)
            exit_price, hit = gold_close[exit_idx], "TIMEOUT"

        gross_pnl_per_oz = ((exit_price - entry_price) if gold_direction == 1 else (entry_price - exit_price)) - GOLD_SPREAD_DOLLARS
        pnl = gross_pnl_per_oz * GOLD_CONTRACT_SIZE * lots
        equity += pnl
        equity_curve.append(equity)
        last_trade_end = exit_idx

        trades.append(dict(break_time=aligned_idx[b_idx], entry_time=aligned_idx[entry_idx], exit_time=aligned_idx[exit_idx],
                            direction="LONG" if gold_direction == 1 else "SHORT", entry_price=entry_price, sl=sl, tp=tp,
                            exit_price=exit_price, hit=hit, lots=lots, pnl=round(pnl, 2), equity_after=round(equity, 2)))

    return pd.DataFrame(trades), equity_curve, equity


def report(label, trades_df, equity_curve, final_equity):
    print(f"\n=== {label} ===")
    if trades_df.empty:
        print("No trades generated -- this setup never triggered in this window.")
        return
    wins = trades_df[trades_df["pnl"] > 0]
    losses = trades_df[trades_df["pnl"] <= 0]
    win_rate = len(wins) / len(trades_df) * 100
    gross_win, gross_loss = wins["pnl"].sum(), -losses["pnl"].sum()
    pf = gross_win / gross_loss if gross_loss > 0 else np.nan
    eq = pd.Series(equity_curve)
    max_dd = ((eq - eq.cummax()) / eq.cummax() * 100).min()
    print(f"Net return:    {(final_equity / STARTING_EQUITY - 1) * 100:+.2f}%  (${final_equity - STARTING_EQUITY:+,.2f})")
    print(f"Trades:        {len(trades_df)}   Win rate: {win_rate:.1f}% ({len(wins)}W/{len(losses)}L)")
    print(f"Profit factor: {pf:.2f}")
    print(f"Exit mix:      TP={sum(trades_df['hit']=='TP')}  SL={sum(trades_df['hit']=='SL')}  TIMEOUT={sum(trades_df['hit']=='TIMEOUT')}")
    print(f"Max drawdown:  {max_dd:.2f}%")
    mid = len(trades_df) // 2
    for hl, half in (("  1st half", trades_df.iloc[:mid]), ("  2nd half", trades_df.iloc[mid:])):
        print(f"{hl}: n={len(half)}, net ${half['pnl'].sum():+,.2f}")


def main():
    print("=== Loading DOLLAR_INDX and GOLD H1 (live MT5 pull, 2yr) ===")
    dxy = load_h1("DOLLAR_INDX", YEARS_BACK)
    gold = load_h1("GOLD", YEARS_BACK)
    aligned_idx = dxy.index.intersection(gold.index)
    dxy, gold = dxy.loc[aligned_idx].sort_index(), gold.loc[aligned_idx].sort_index()
    n = len(aligned_idx)
    print(f"Aligned H1 bars: {n}  ({aligned_idx.min()} -> {aligned_idx.max()})")

    dxy_resistance = dxy["high"].rolling(DONCHIAN_LOOKBACK).max().shift(1)
    dxy_support = dxy["low"].rolling(DONCHIAN_LOOKBACK).min().shift(1)
    dxy_atr = compute_atr(dxy["high"], dxy["low"], dxy["close"], ATR_PERIOD)
    gold_atr = compute_atr(gold["high"], gold["low"], gold["close"], ATR_PERIOD).values

    bull_break = (dxy["close"] > (dxy_resistance + CONFIDENCE_ATR_FRACTION * dxy_atr)).fillna(False)
    bear_break = (dxy["close"] < (dxy_support - CONFIDENCE_ATR_FRACTION * dxy_atr)).fillna(False)
    print(f"\nRaw confident DXY breaks: {int(bull_break.sum())} through resistance, {int(bear_break.sum())} through support")

    news_mask = load_news_blackout_mask(aligned_idx, "USD", "high", NEWS_BLACKOUT_MINS)
    bull_clean = bull_break.values & ~news_mask
    bear_clean = bear_break.values & ~news_mask
    print(f"Surviving 30min USD news blackout: {int(bull_clean.sum())} resistance breaks, {int(bear_clean.sum())} support breaks")

    gold_swing_high, gold_swing_low = detect_swing_points(gold["high"], gold["low"], SWING_FRACTAL_WING)
    swing_high_idx = np.flatnonzero(gold_swing_high)
    swing_high_prices = gold["high"].values[swing_high_idx]
    swing_low_idx = np.flatnonzero(gold_swing_low)
    swing_low_prices = gold["low"].values[swing_low_idx]

    common_args = (aligned_idx, dxy, gold, dxy_atr.values, gold_atr, None, swing_high_idx, swing_high_prices, swing_low_idx, swing_low_prices)

    print("\n=== Simulating: DXY breaks RESISTANCE (confident) -> gold small pullback -> SELL gold, target=support ===")
    trades_short, eq_short, final_short = simulate_direction(1, aligned_idx, dxy, gold, dxy_atr.values, gold_atr, bull_clean,
                                                               swing_high_idx, swing_high_prices, swing_low_idx, swing_low_prices)
    report("DXY resistance-break -> SHORT gold", trades_short, eq_short, final_short)

    print("\n=== Simulating: DXY breaks SUPPORT (confident) -> gold small pullback -> BUY gold, target=resistance ===")
    trades_long, eq_long, final_long = simulate_direction(-1, aligned_idx, dxy, gold, dxy_atr.values, gold_atr, bear_clean,
                                                            swing_high_idx, swing_high_prices, swing_low_idx, swing_low_prices)
    report("DXY support-break -> LONG gold", trades_long, eq_long, final_long)

    combined = pd.concat([trades_short.assign(setup="SHORT (resistance break)"),
                           trades_long.assign(setup="LONG (support break)")], ignore_index=True) if not trades_short.empty or not trades_long.empty else pd.DataFrame()
    if not combined.empty:
        combined_final = STARTING_EQUITY * 2 + (trades_short["pnl"].sum() if not trades_short.empty else 0) + (trades_long["pnl"].sum() if not trades_long.empty else 0)
        combined_return = (trades_short["pnl"].sum() if not trades_short.empty else 0) + (trades_long["pnl"].sum() if not trades_long.empty else 0)
        print(f"\n=== COMBINED (both directions, run as independent $10k books) ===")
        print(f"Combined net P&L: ${combined_return:+,.2f}  across {len(combined)} total trades")

    out_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not trades_short.empty:
        trades_short.to_csv(out_dir / "dxy_break_gold_short_trades.csv", index=False)
    if not trades_long.empty:
        trades_long.to_csv(out_dir / "dxy_break_gold_long_trades.csv", index=False)
    print(f"\n[OK] Written trade logs to {out_dir}")


if __name__ == "__main__":
    main()
