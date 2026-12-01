"""
Tests a genuinely new lever for TrendBreakoutManager.mq5's post-event
trend-continuation idea, built at the user's request 2026-08-12 ("some
work done on post event trend continuation... look at ways to make this
profitable"). The EA's own header (v1.01 status note) explicitly says the
remaining gap needs "a genuinely different lever," not more tuning of the
same two knobs -- and notably, the EA currently AVOIDS trading near news
(InpUseNewsFilter blocks entries +/-30min around a high-impact release,
treating news as noise risk) despite being framed as a general breakout
detector with no real reason to prefer ANY sharp move over another.

The hypothesis tested here inverts that: instead of detecting a breakout
ANYWHERE and filtering by ADX/continuation alone, REQUIRE it to occur
within a window after a scheduled high-impact release -- i.e. condition
specifically on "a real external catalyst just confirmed this move,"
which is exactly the thesis NewsStraddleManager already validated
(+19.5% FX) for its own, different entry mechanism. If a big chunk of
TrendBreakoutManager's false-positive breakouts are noise-driven technical
levels with no real catalyst behind them, news-gating should raise the
reach-breakeven rate (the EA's own diagnosed shortfall: 55-58% vs the
~65-70% needed) even if it trades far less often.

Reproduces the EA's exact default entry mechanics as closely as a Python
first-pass allows (same discipline as ema_cross_trend_backtest.py --
Python filters the idea first, MT5 Strategy Tester validates for real):
M15 signal timeframe, Donchian(150) breakout by >=0.5xATR(14), ADX(14)>=35,
3-bar continuation confirmation (price still beyond the ORIGINAL breakout
level 3 bars later), 2.5xATR initial stop, breakeven at 0.5xATR then
chandelier trailing at 0.5xATR -- the EA's own "proven pattern" exit,
simplified only in that breakeven is exact (no small buffer) rather than
whatever exact buffer the EA's MinStopDistancePrice()-floored version uses.

Two variants, same everything else: BASELINE (every qualifying breakout,
matching the EA's current default) vs NEWS-GATED (only breakouts within
InpNewsGateMinutes of a high-impact EUR or USD calendar event -- EURUSD
specifically, the EA's own most-tested symbol).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

SYMBOL = "EURUSD"
YEARS_BACK = 2
SIGNAL_TF_MIN = 15  # PERIOD_M15
DONCHIAN_PERIOD = 150
ATR_PERIOD = 14
MIN_BREAKOUT_ATR_FRACTION = 0.50
ADX_PERIOD = 14
ADX_MIN_LEVEL = 35.0
CONTINUATION_BARS = 3
ATR_SL_MULTIPLE = 2.5
BREAKEVEN_TRIGGER_ATR_FRACTION = 0.50
TRAIL_ATR_FRACTION = 0.50
SPREAD_PIPS = 0.8
PIP_SIZE = 0.0001
PIP_VALUE_PER_LOT = 10.0
STARTING_EQUITY = 10000.0
RISK_PERCENT = 0.5
LOT_STEP, LOT_MIN, LOT_MAX = 0.01, 0.01, 50.0
MIN_STOP_PIPS = 25.0  # this broker's real floor, same lesson as ema_cross_trend_backtest.py

# News-gate windows to test, in minutes AFTER a qualifying high-impact release
NEWS_GATE_WINDOWS_MIN = [(0, 60), (0, 120), (15, 120), (0, 240)]
NEWS_MIN_IMPACT = "high"


def load_m1_close_ohlc(symbol):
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


def resample_ohlc(df, minutes):
    rule = f"{minutes}min"
    return pd.DataFrame({
        "open": df["open"].resample(rule).first(),
        "high": df["high"].resample(rule).max(),
        "low": df["low"].resample(rule).min(),
        "close": df["close"].resample(rule).last(),
    }).dropna()


def compute_atr(high, low, close, period):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean(), tr


def compute_adx(high, low, close, period):
    """Standard Wilder ADX."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    _, tr = compute_atr(high, low, close, period)

    def wilder_smooth(series, period):
        # numpy-array loop, not pandas .iloc -- a per-row .iloc assignment loop over a
        # multi-year M15 series (tens of thousands of bars) is slow enough to matter.
        s = np.asarray(series, dtype=float)
        smoothed = pd.Series(s, index=high.index).rolling(period).sum().values.copy()
        for i in range(period, len(s)):
            prev = smoothed[i - 1]
            if np.isnan(prev):
                continue
            smoothed[i] = prev - (prev / period) + s[i]
        return pd.Series(smoothed, index=high.index)

    tr_smooth = wilder_smooth(tr.fillna(0), period)
    plus_dm_smooth = wilder_smooth(plus_dm, period)
    minus_dm_smooth = wilder_smooth(minus_dm, period)

    plus_di = 100 * (plus_dm_smooth / tr_smooth)
    minus_di = 100 * (minus_dm_smooth / tr_smooth)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = dx.rolling(period).mean()
    return adx


def detect_signals(df):
    """Returns sig_long/sig_bear boolean arrays (Donchian+ATR+ADX gate, NOT yet
    continuation-confirmed -- that's applied separately per-variant since it shares
    the same detection but the ENTRY bar differs)."""
    donchian_high = df["high"].rolling(DONCHIAN_PERIOD).max().shift(1)  # channel EXCLUDING current bar
    donchian_low = df["low"].rolling(DONCHIAN_PERIOD).min().shift(1)
    atr, _ = compute_atr(df["high"], df["low"], df["close"], ATR_PERIOD)
    adx = compute_adx(df["high"], df["low"], df["close"], ADX_PERIOD)

    breakout_up = df["close"] > (donchian_high + MIN_BREAKOUT_ATR_FRACTION * atr)
    breakout_down = df["close"] < (donchian_low - MIN_BREAKOUT_ATR_FRACTION * atr)
    adx_ok = adx >= ADX_MIN_LEVEL

    return (breakout_up & adx_ok).fillna(False), (breakout_down & adx_ok).fillna(False), donchian_high, donchian_low, atr


def apply_continuation(sig, level, close, direction):
    """direction=1 (long): confirmed if close CONTINUATION_BARS later is still above the
    ORIGINAL breakout level (locked in at detection). direction=-1: still below."""
    confirmed = np.zeros(len(sig), dtype=bool)
    sig_idx = np.flatnonzero(sig.values)
    n = len(sig)
    for i in sig_idx:
        j = i + CONTINUATION_BARS
        if j >= n:
            continue
        lvl = level.iloc[i]
        if pd.isna(lvl):
            continue
        if direction == 1 and close.iloc[j] > lvl:
            confirmed[j] = True
        elif direction == -1 and close.iloc[j] < lvl:
            confirmed[j] = True
    return confirmed


def load_news_gate_mask(index, gate_before_min, gate_after_min):
    """True at bar i if a high-impact EUR or USD event occurred within
    [-gate_before_min, +gate_after_min] minutes of bar i's timestamp."""
    nadir_root = Path(__file__).resolve().parents[4]
    cal_path = nadir_root / "data" / "calendar" / "event_history.csv"
    cal = pd.read_csv(cal_path, parse_dates=["timestamp"])
    cal = cal[(cal["currency"].isin(["EUR", "USD"])) & (cal["impact"].str.lower() == NEWS_MIN_IMPACT)]
    event_times = cal["timestamp"].sort_values().values

    idx_vals = index.values.astype("datetime64[ns]")
    mask = np.zeros(len(idx_vals), dtype=bool)
    lo = idx_vals - np.timedelta64(gate_after_min, "m")   # bar time must be within this many min AFTER an event
    hi = idx_vals + np.timedelta64(gate_before_min, "m")  # ...or up to this many min BEFORE (usually 0)
    for et in event_times:
        # event qualifies for bar i if et is between (bar_time - gate_after, bar_time + gate_before)
        mask |= (et >= lo) & (et <= hi)
    return mask


def calc_lots(equity, stop_distance_price):
    risk_money = equity * (RISK_PERCENT / 100.0)
    stop_pips = stop_distance_price / PIP_SIZE
    if stop_pips <= 0:
        return LOT_MIN
    lots = risk_money / (stop_pips * PIP_VALUE_PER_LOT)
    lots = np.floor(lots / LOT_STEP) * LOT_STEP
    return float(np.clip(lots, LOT_MIN, LOT_MAX)) if lots > 0 else LOT_MIN


def simulate(o, h, l, c, atr_v, entries, n):
    """entries: array of 0 (none), 1 (long), -1 (short) at the bar the continuation
    confirms -- filled at NEXT bar's open. Breakeven-then-trail exit, 25pip floor."""
    min_stop_price = MIN_STOP_PIPS * PIP_SIZE
    trades = []
    equity = STARTING_EQUITY
    equity_curve = [equity]
    position = None

    for i in range(1, n - 1):
        if position is None:
            if entries[i] == 0 or np.isnan(atr_v[i]):
                continue
            direction = int(entries[i])
            entry_price = o[i + 1]
            entry_atr = atr_v[i]
            # sl_dist is FIXED at entry (matches g_positions[idx].slDistance in the real EA --
            # ManagePositionExit reads that stored value every tick, it never recomputes ATR).
            sl_dist = max(ATR_SL_MULTIPLE * entry_atr, min_stop_price)
            stop = entry_price - sl_dist if direction == 1 else entry_price + sl_dist
            lots = calc_lots(equity, sl_dist)
            position = dict(direction=direction, entry_price=entry_price, stop=stop, extreme=entry_price,
                             lots=lots, sl_dist=sl_dist, breakeven_done=False, entry_idx=i + 1)
            continue

        j = i
        d = position["direction"]
        exit_price = None
        favorable_move = (h[j] - position["entry_price"]) if d == 1 else (position["entry_price"] - l[j])
        # Both the breakeven trigger AND the trail distance are fractions of the FIXED, already-
        # floored sl_dist -- NOT live ATR. This is the real bug this Python replica had to catch:
        # using raw M15 ATR (~3 pips) instead of the realized, 25-pip-floored sl_dist (~12.5 pips at
        # the 0.5 fraction) made the breakeven trigger razor-thin relative to ordinary bar noise,
        # producing an artificial "scratch at breakeven almost every time" result that doesn't
        # reflect the actual EA's live behavior.
        be_trigger = BREAKEVEN_TRIGGER_ATR_FRACTION * position["sl_dist"]
        trail_dist = max(TRAIL_ATR_FRACTION * position["sl_dist"], min_stop_price)
        be_buffer = 0.5 * PIP_SIZE  # matches the real EA's "5 * point" buffer on a 5-digit broker

        if d == 1:
            position["extreme"] = max(position["extreme"], h[j])
            if not position["breakeven_done"] and favorable_move >= be_trigger:
                position["breakeven_done"] = True
                position["stop"] = max(position["stop"], position["entry_price"] + be_buffer)
            if position["breakeven_done"]:
                candidate = position["extreme"] - trail_dist
                position["stop"] = max(position["stop"], candidate)
            if l[j] <= position["stop"]:
                exit_price = position["stop"]
        else:
            position["extreme"] = min(position["extreme"], l[j])
            if not position["breakeven_done"] and favorable_move >= be_trigger:
                position["breakeven_done"] = True
                position["stop"] = min(position["stop"], position["entry_price"] - be_buffer)
            if position["breakeven_done"]:
                candidate = position["extreme"] + trail_dist
                position["stop"] = min(position["stop"], candidate)
            if h[j] >= position["stop"]:
                exit_price = position["stop"]

        if exit_price is not None:
            raw_pips = (exit_price - position["entry_price"]) / PIP_SIZE * d
            pips = raw_pips - SPREAD_PIPS
            pnl = pips * PIP_VALUE_PER_LOT * position["lots"]
            equity += pnl
            trades.append(dict(direction="LONG" if d == 1 else "SHORT", pips=pips, lots=position["lots"], pnl=pnl,
                                equity_after=equity, entry_idx=position["entry_idx"], exit_idx=j))
            position = None
            equity_curve.append(equity)

    return pd.DataFrame(trades), equity_curve, equity


def summarize(label, trades_df, equity_curve, final_equity):
    if trades_df.empty:
        return dict(label=label, n_trades=0)
    wins = trades_df[trades_df["pnl"] > 0]
    losses = trades_df[trades_df["pnl"] <= 0]
    win_rate = len(wins) / len(trades_df) * 100
    gross_win = wins["pnl"].sum()
    gross_loss = -losses["pnl"].sum()
    pf = gross_win / gross_loss if gross_loss > 0 else np.nan
    eq = pd.Series(equity_curve)
    max_dd = ((eq - eq.cummax()) / eq.cummax() * 100).min()
    return dict(label=label, n_trades=len(trades_df), win_rate_pct=round(win_rate, 2),
                profit_factor=round(pf, 3) if not np.isnan(pf) else np.nan,
                net_return_pct=round((final_equity / STARTING_EQUITY - 1) * 100, 2),
                net_pips=round(trades_df["pips"].sum(), 1), max_drawdown_pct=round(max_dd, 2))


def main():
    print(f"=== Loading {SYMBOL} M1, resampling to M{SIGNAL_TF_MIN} ===")
    m1 = load_m1_close_ohlc(SYMBOL)
    cutoff = m1.index.max() - pd.DateOffset(years=YEARS_BACK)
    m1 = m1[m1.index >= cutoff]
    df = resample_ohlc(m1, SIGNAL_TF_MIN)
    print(f"M{SIGNAL_TF_MIN} bars: {len(df)}  ({df.index.min()} -> {df.index.max()})")

    print("\n=== Detecting Donchian+ATR+ADX breakout signals (EA's exact default thresholds) ===")
    sig_up, sig_down, donch_hi, donch_lo, atr = detect_signals(df)
    print(f"Raw breakout+ADX signals: {int(sig_up.sum())} up, {int(sig_down.sum())} down")

    confirmed_up = apply_continuation(sig_up, donch_hi + MIN_BREAKOUT_ATR_FRACTION * atr, df["close"], 1)
    confirmed_down = apply_continuation(sig_down, donch_lo - MIN_BREAKOUT_ATR_FRACTION * atr, df["close"], -1)
    entries_all = np.where(confirmed_up, 1, np.where(confirmed_down, -1, 0))
    print(f"After {CONTINUATION_BARS}-bar continuation confirmation: {int((entries_all==1).sum())} long, "
          f"{int((entries_all==-1).sum())} short tradeable entries")

    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    atr_v = atr.values
    n = len(df)

    print("\n=== BASELINE: every confirmed breakout (matches the EA's current default) ===")
    trades_base, eq_base, final_base = simulate(o, h, l, c, atr_v, entries_all, n)
    row_base = summarize("Baseline (no news gate)", trades_base, eq_base, final_base)
    print(row_base)

    results = [row_base]
    for before_min, after_min in NEWS_GATE_WINDOWS_MIN:
        mask = load_news_gate_mask(df.index, before_min, after_min)
        entries_gated = np.where(mask, entries_all, 0)
        n_gated = int((entries_gated != 0).sum())
        label = f"News-gated (0-{after_min}min after high-impact EUR/USD)" if before_min == 0 else \
                f"News-gated ({before_min}-{after_min}min after high-impact EUR/USD)"
        trades_g, eq_g, final_g = simulate(o, h, l, c, atr_v, entries_gated, n)
        row = summarize(label, trades_g, eq_g, final_g)
        results.append(row)
        print(f"\n=== {label} === ({n_gated} qualifying entries)")
        print(row)

    results_df = pd.DataFrame(results)
    print("\n=== ALL VARIANTS ===")
    print(results_df.to_string(index=False))

    out_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "trend_breakout_news_gated_summary.csv", index=False)
    print(f"\n[OK] Written -> {out_dir / 'trend_breakout_news_gated_summary.csv'}")


if __name__ == "__main__":
    main()
