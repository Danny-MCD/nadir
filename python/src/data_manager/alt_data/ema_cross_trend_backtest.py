"""
Full 2-year EURUSD M1 backtest of a genuinely common retail strategy, run at
the user's request 2026-08-11: EMA(9)/EMA(21) cross entries, taken ONLY in
the prevailing trend direction, EURUSD M1, 0.8 pip flat spread cost.

v1 (chandelier trailing stop only, 1.5x ATR, no broker stop floor) was a
decisive failure: 17.2% win rate, PF 0.08, simulated account wiped out
within 3 months. Diagnosing the trade log directly explained why, very
concretely: initial stop distances were only ~1.5-3 pips (M1 ATR is tiny),
requiring lot sizes up to 5.7 to risk just 0.5% of equity on such a tight
stop -- and 40% of ALL losing trades exited within 1 minute of entry, 72.5%
within 3 minutes. That's not "the market disagreeing with the signal," it's
ordinary bar-to-bar M1 noise triggering a stop that was never wide enough
to survive it. It's also flatly unrealistic: the user's own broker enforces
a 25-pip MINIMUM stop distance (SYMBOL_TRADE_STOPS_LEVEL-style, a real,
common broker constraint), so v1's 1.5-3 pip stops could never have been
placed on the real account at all.

v2 adds a real MIN_STOP_PIPS floor (25 pips, the user's own broker figure)
enforced on every stop -- initial AND every trailing update -- and supports
TWO exit modes, both requested:

  - TRAILING: same chandelier mechanic as v1 (ratchets with the running
    favorable extreme, never loosens), but a candidate trail update is now
    REJECTED (stop stays put) if it would land closer than MIN_STOP_PIPS to
    the bar's own close -- simulating a broker that would simply refuse an
    over-tight stop modification, not an assumption-free "trail as tight as
    the math wants."

  - FIXED BRACKET: SL = max(SL_ATR_MULT x ATR(14) at entry, MIN_STOP_PIPS),
    TP computed FROM that realized SL distance (TP = TP_TO_SL_RATIO x SL
    distance) -- same structural reward:risk construction every EA in this
    project already uses, so "2x loss / 5x profit" and "3x stop / 10x
    profit take" both reduce to a clean SL_ATR_MULT + TP_TO_SL_RATIO pair
    (2/2.5 and 3/3.33 respectively) rather than two independently-invented
    numbers.

Everything else unchanged from v1: EMA50/200+price trend filter (same
convention as DAI_GaugeDashboard/InstitutionalCandle/FailedDayHighLow),
bar-close signal -> next-bar-open fill (no lookahead), one position at a
time, fixed-fractional 0.5% risk sizing on $10,000 starting equity (same
CalcLotSize convention every Zenith EA uses), wick-inclusive stop touch
filled at the stop level (no slippage modeled -- first-pass filter, not a
tick-level sim).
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
EMA_FAST, EMA_SLOW = 9, 21          # entry signal
TREND_EMA_FAST, TREND_EMA_SLOW = 50, 200   # trend filter, same convention as DAI_GaugeDashboard/InstitutionalCandle
ATR_PERIOD = 14
SPREAD_PIPS = 0.8                   # user-specified, matches this broker's real measured EURUSD median spread
MIN_STOP_PIPS = 25.0                # the user's own broker's real minimum stop distance
PIP_SIZE = 0.0001
PIP_VALUE_PER_LOT = 10.0            # USD per pip per standard lot -- exact for EURUSD (USD is the quote currency)
STARTING_EQUITY = 10000.0
RISK_PERCENT = 0.5                  # matches every Zenith EA's default InpRiskPercent
LOT_STEP, LOT_MIN, LOT_MAX = 0.01, 0.01, 50.0

# Variants to run: (label, mode, params). mode="trail" uses trail_mult (ATR multiple,
# chandelier). mode="bracket" uses sl_mult (ATR multiple, floored at MIN_STOP_PIPS) +
# tp_ratio (TP distance as a multiple of the REALIZED, possibly-floored SL distance).
VARIANTS = [
    ("v1 baseline (no floor, 1.5x trail) -- for reference, already run", "trail", dict(trail_mult=1.5, enforce_floor=False)),
    ("Trail 1.5x ATR + 25pip floor", "trail", dict(trail_mult=1.5, enforce_floor=True)),
    ("Trail 3.0x ATR + 25pip floor", "trail", dict(trail_mult=3.0, enforce_floor=True)),
    ("Trail 5.0x ATR + 25pip floor", "trail", dict(trail_mult=5.0, enforce_floor=True)),
    ("Trail 8.0x ATR + 25pip floor", "trail", dict(trail_mult=8.0, enforce_floor=True)),
    ("Bracket 2x SL / 5x TP (2.5R)", "bracket", dict(sl_mult=2.0, tp_ratio=2.5)),
    ("Bracket 3x SL / 10x TP (3.33R)", "bracket", dict(sl_mult=3.0, tp_ratio=10.0 / 3.0)),
]
# Optimization grid layered on top, same bracket/trail mechanics, to answer "or optimize
# what you think is most profitable" -- swept AFTER the requested variants above so those
# specific numbers are always reported even if the grid finds something better.
OPT_SL_MULTS = (1.0, 1.5, 2.0, 3.0, 4.0)
OPT_TP_RATIOS = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
OPT_TRAIL_MULTS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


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


def compute_atr(high, low, close, period):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def calc_lots(equity, stop_distance_price):
    risk_money = equity * (RISK_PERCENT / 100.0)
    stop_pips = stop_distance_price / PIP_SIZE
    if stop_pips <= 0:
        return LOT_MIN
    lots = risk_money / (stop_pips * PIP_VALUE_PER_LOT)
    lots = np.floor(lots / LOT_STEP) * LOT_STEP
    return float(np.clip(lots, LOT_MIN, LOT_MAX)) if lots > 0 else LOT_MIN


def simulate(o, h, l, c, atr_v, sig_long, sig_short, times, n, mode, trail_mult=None,
             sl_mult=None, tp_ratio=None, enforce_floor=True):
    """One full pass over the pre-computed bar arrays. mode='trail' -> chandelier trailing
    stop (trail_mult x ATR, floor-respecting ratchet). mode='bracket' -> fixed SL/TP set at
    entry (sl_mult x ATR floored at MIN_STOP_PIPS, TP = tp_ratio x the REALIZED SL distance).
    Returns (trades_df, equity_curve_list, final_equity)."""
    min_stop_price = MIN_STOP_PIPS * PIP_SIZE
    trades = []
    equity = STARTING_EQUITY
    equity_curve = [equity]
    position = None

    for i in range(1, n - 1):
        if position is None:
            if np.isnan(atr_v[i]):
                continue
            if sig_long[i] or sig_short[i]:
                direction = 1 if sig_long[i] else -1
                entry_price = o[i + 1]
                entry_atr = atr_v[i]
                if mode == "trail":
                    base_dist = trail_mult * entry_atr
                    dist = max(base_dist, min_stop_price) if enforce_floor else base_dist
                    stop = entry_price - dist if direction == 1 else entry_price + dist
                    tp = None
                else:  # bracket
                    sl_dist = max(sl_mult * entry_atr, min_stop_price)
                    tp_dist = tp_ratio * sl_dist
                    stop = entry_price - sl_dist if direction == 1 else entry_price + sl_dist
                    tp = entry_price + tp_dist if direction == 1 else entry_price - tp_dist
                stop_dist = abs(entry_price - stop)
                lots = calc_lots(equity, stop_dist)
                position = dict(direction=direction, entry_price=entry_price, stop=stop, tp=tp,
                                 extreme=entry_price, lots=lots, entry_time=times[i + 1])
            continue

        # j=i is the fill bar itself (see v1's off-by-one fix) -- same-bar adverse wick is real risk.
        j = i
        d = position["direction"]
        exit_price = None
        if d == 1:
            position["extreme"] = max(position["extreme"], h[j])
            if mode == "trail" and not np.isnan(atr_v[j]):
                candidate = position["extreme"] - trail_mult * atr_v[j]
                # A broker with a real minimum stop distance will simply REJECT a trail update
                # that would land closer than MIN_STOP_PIPS to the current price -- simulate
                # that by only accepting the ratchet if it clears the floor from this bar's close.
                if not enforce_floor or (c[j] - candidate) >= min_stop_price:
                    position["stop"] = max(position["stop"], candidate)
            if l[j] <= position["stop"]:
                exit_price = position["stop"]
            elif position["tp"] is not None and h[j] >= position["tp"]:
                exit_price = position["tp"]
        else:
            position["extreme"] = min(position["extreme"], l[j])
            if mode == "trail" and not np.isnan(atr_v[j]):
                candidate = position["extreme"] + trail_mult * atr_v[j]
                if not enforce_floor or (candidate - c[j]) >= min_stop_price:
                    position["stop"] = min(position["stop"], candidate)
            if h[j] >= position["stop"]:
                exit_price = position["stop"]
            elif position["tp"] is not None and l[j] <= position["tp"]:
                exit_price = position["tp"]

        if exit_price is not None:
            raw_pips = (exit_price - position["entry_price"]) / PIP_SIZE * d
            pips = raw_pips - SPREAD_PIPS
            pnl = pips * PIP_VALUE_PER_LOT * position["lots"]
            equity += pnl
            trades.append(dict(direction="LONG" if d == 1 else "SHORT", entry_time=position["entry_time"],
                                exit_time=times[j], entry_price=position["entry_price"], exit_price=exit_price,
                                pips=pips, lots=position["lots"], pnl=pnl, equity_after=equity))
            position = None
            equity_curve.append(equity)

    return pd.DataFrame(trades), equity_curve, equity


def summarize(label, trades_df, equity_curve, final_equity):
    if trades_df.empty:
        return dict(label=label, n_trades=0, win_rate_pct=np.nan, profit_factor=np.nan,
                    net_return_pct=np.nan, net_pips=np.nan, max_drawdown_pct=np.nan,
                    avg_win_pips=np.nan, avg_loss_pips=np.nan)
    wins = trades_df[trades_df["pnl"] > 0]
    losses = trades_df[trades_df["pnl"] <= 0]
    win_rate = len(wins) / len(trades_df) * 100
    gross_win = wins["pnl"].sum()
    gross_loss = -losses["pnl"].sum()
    profit_factor = gross_win / gross_loss if gross_loss > 0 else np.nan
    eq_series = pd.Series(equity_curve)
    running_max = eq_series.cummax()
    max_dd = ((eq_series - running_max) / running_max * 100).min()
    return dict(
        label=label, n_trades=len(trades_df), win_rate_pct=round(win_rate, 2),
        profit_factor=round(profit_factor, 3) if not np.isnan(profit_factor) else np.nan,
        net_return_pct=round((final_equity / STARTING_EQUITY - 1) * 100, 2),
        net_pips=round(trades_df["pips"].sum(), 1), max_drawdown_pct=round(max_dd, 2),
        avg_win_pips=round(wins["pips"].mean(), 3) if len(wins) else np.nan,
        avg_loss_pips=round(losses["pips"].mean(), 3) if len(losses) else np.nan,
    )


def main():
    print(f"=== Loading {SYMBOL} M1 OHLC ===")
    df = load_m1_ohlc(SYMBOL)
    cutoff = df.index.max() - pd.DateOffset(years=YEARS_BACK)
    df = df[df.index >= cutoff].copy()
    print(f"Bars (last {YEARS_BACK}yr): {len(df)}  ({df.index.min()} -> {df.index.max()})")

    print("\n=== Computing indicators (shared across every variant below) ===")
    ema_fast = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    ema_slow = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    trend_fast = df["close"].ewm(span=TREND_EMA_FAST, adjust=False).mean()
    trend_slow = df["close"].ewm(span=TREND_EMA_SLOW, adjust=False).mean()
    atr = compute_atr(df["high"], df["low"], df["close"], ATR_PERIOD)

    diff = ema_fast - ema_slow
    prev_diff = diff.shift(1)
    cross_bull = ((prev_diff <= 0) & (diff > 0)).fillna(False)
    cross_bear = ((prev_diff >= 0) & (diff < 0)).fillna(False)
    trend_up = (trend_fast > trend_slow) & (df["close"] > trend_fast)
    trend_down = (trend_fast < trend_slow) & (df["close"] < trend_fast)

    n_bull_trend = int((cross_bull & trend_up).sum())
    n_bear_trend = int((cross_bear & trend_down).sum())
    print(f"EMA{EMA_FAST}/{EMA_SLOW} trend-filtered tradeable signals: {n_bull_trend} bull, {n_bear_trend} bear")

    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    atr_v = atr.values
    sig_long = (cross_bull & trend_up).values
    sig_short = (cross_bear & trend_down).values
    times = df.index.values
    n = len(df)
    args = (o, h, l, c, atr_v, sig_long, sig_short, times, n)

    print(f"\n=== Running {len(VARIANTS)} requested variants + a {len(OPT_SL_MULTS)*len(OPT_TP_RATIOS)}-bracket "
          f"x {len(OPT_TRAIL_MULTS)}-trail optimization sweep ===")
    results = []
    trades_by_label = {}

    for label, mode, params in VARIANTS:
        print(f"  {label} ...")
        trades_df, eq_curve, final_eq = simulate(*args, mode=mode, **params)
        row = summarize(label, trades_df, eq_curve, final_eq)
        row["mode"] = mode
        row.update({k: v for k, v in params.items()})
        results.append(row)
        trades_by_label[label] = trades_df

    print("  ... optimization sweep (bracket mode) ...")
    for sl_mult in OPT_SL_MULTS:
        for tp_ratio in OPT_TP_RATIOS:
            label = f"[opt] Bracket {sl_mult}x SL / {tp_ratio}x TP"
            trades_df, eq_curve, final_eq = simulate(*args, mode="bracket", sl_mult=sl_mult, tp_ratio=tp_ratio)
            row = summarize(label, trades_df, eq_curve, final_eq)
            row.update(mode="bracket", sl_mult=sl_mult, tp_ratio=tp_ratio)
            results.append(row)
            trades_by_label[label] = trades_df

    print("  ... optimization sweep (trail mode) ...")
    for trail_mult in OPT_TRAIL_MULTS:
        label = f"[opt] Trail {trail_mult}x ATR + 25pip floor"
        trades_df, eq_curve, final_eq = simulate(*args, mode="trail", trail_mult=trail_mult, enforce_floor=True)
        row = summarize(label, trades_df, eq_curve, final_eq)
        row.update(mode="trail", trail_mult=trail_mult, enforce_floor=True)
        results.append(row)
        trades_by_label[label] = trades_df

    results_df = pd.DataFrame(results)
    ranked = results_df.sort_values("net_return_pct", ascending=False)

    print("\n=== ALL VARIANTS, ranked by net return% ===")
    display_cols = ["label", "n_trades", "win_rate_pct", "profit_factor", "net_return_pct",
                     "net_pips", "max_drawdown_pct", "avg_win_pips", "avg_loss_pips"]
    print(ranked[display_cols].to_string(index=False))

    best_label = ranked.iloc[0]["label"]
    best_trades = trades_by_label[best_label]
    print(f"\n=== Best performer: {best_label} ===")
    if not best_trades.empty:
        mid = len(best_trades) // 2
        first_half, second_half = best_trades.iloc[:mid], best_trades.iloc[mid:]
        for hlabel, half in (("First half", first_half), ("Second half", second_half)):
            hw = half[half["pnl"] > 0]
            hwr = len(hw) / len(half) * 100 if len(half) else np.nan
            print(f"  {hlabel}: n={len(half)}, win rate {hwr:.1f}%, avg pips/trade {half['pips'].mean():+.3f}, "
                  f"net pips {half['pips'].sum():+.1f}")

    out_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"
    out_dir.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out_dir / "ema_cross_trend_backtest_summary.csv", index=False)
    best_trades.to_csv(out_dir / "ema_cross_trend_backtest_trades.csv", index=False)
    print(f"\n[OK] Written -> {out_dir / 'ema_cross_trend_backtest_summary.csv'} (all variants) "
          f"and ema_cross_trend_backtest_trades.csv (best performer's trade log only)")


if __name__ == "__main__":
    main()
