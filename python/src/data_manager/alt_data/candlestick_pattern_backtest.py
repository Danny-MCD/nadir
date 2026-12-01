"""
Tests DAI_Candlesticks.mq5's own pattern definitions -- same shape
thresholds, same support/resistance-proximity mechanic -- against real
historical price data. Built directly from the user's live feedback on
that indicator: is any of this actually predictive, or is it textbook
folklore? Answers two separate questions:

  1. Does each named pattern show a real forward-return edge vs. the
     symbol/timeframe's own unconditional baseline (the SAME excess-t-
     stat screening discipline as pattern_scanner.py/microstructure_
     pattern_scanner.py), once backtested with real one-position-at-a-
     time costs against a buy-and-hold benchmark and a first-half/
     second-half consistency check?
  2. Does the SAME pattern perform differently when it forms near a
     swing-fractal support/resistance level vs. when it doesn't -- i.e.
     is the S/R-proximity weight boost DAI_Candlesticks.mq5 v1.01 applies
     actually justified by the data, or assumed?

Pattern shape thresholds below are copy-identical to DAI_Candlesticks.
mq5's own input defaults (InpDojiBodyMaxFraction, InpHammerWickMultiple,
etc.) -- this backtests the exact patterns the indicator draws, not a
reinterpretation of them. If the indicator's inputs are ever retuned,
these constants should be retuned to match, or the two will silently
drift apart.

Position in the array: unlike the rest of this project's date-indexed
event sources, candlestick patterns can recur many times within a single
calendar day on an intraday timeframe -- everything here is BAR-INDEXED,
not date-indexed, and the backtest simulation is adapted accordingly
(still one-position-at-a-time, still cost-adjusted, still benchmarked
against buy-and-hold over the identical bar range).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.local_settings import find_data_library_root

DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"

# --- Shape thresholds, copy-identical to DAI_Candlesticks.mq5's own input defaults ---
DOJI_BODY_MAX_FRACTION = 0.10
DOJI_WICK_DOMINANCE_FRACTION = 0.60
HAMMER_WICK_MULTIPLE = 2.0
HAMMER_OPPOSITE_WICK_MAX_FRACTION = 0.30
PINBAR_WICK_MULTIPLE = 2.0
PINBAR_WICK_RANGE_FRACTION = 0.60
MARUBOZU_BODY_MIN_FRACTION = 0.90
SPINNING_TOP_BODY_MAX_FRACTION = 0.30
TREND_CONTEXT_EMA_PERIOD = 20
OUTSIDE_CANDLE_LOOKBACK = 3
RANGE_POSITION_THRESHOLD = 0.25
SR_SWING_WING = 2               # 5-bar fractal, matches InpSRSwingWing
SR_PROXIMITY_ATR_FRACTION = 0.30
ATR_PERIOD = 14

MIN_SAMPLE = 30           # higher than the daily alt-data floor (15) since intraday
                           # timeframes generate far more bars -- a "significant"
                           # result on a thin sample here is even less trustworthy
HORIZONS_BARS = (1, 3, 5)
STARTING_EQUITY = 10_000.0
POSITION_FRACTION = 0.25
# Round-trip cost, live-measured-equivalent conventions already used elsewhere in this
# project (GOLD 0.05%, FX majors far tighter). Padded the same way as everywhere else.
ROUND_TRIP_COST_PCT = {"EURUSD": 0.02, "GOLD": 0.05}

TIMEFRAME_MAP = {"M15": 15, "H1": 60, "H4": 240, "D1": 1440}


def load_mt5_bars(symbol, timeframe_label, start_year=2018, force_refresh=False):
    """Live MT5 pull for one symbol/timeframe, cached to the shared library
    under raw/candlestick_backtest/ -- same refresh-on-request convention
    as commodity_prices.py's load_mt5_daily(), just intraday-capable."""
    root = find_data_library_root()
    if root is None:
        raise FileNotFoundError("Shared DAI-DataLibrary not found.")
    out_dir = root / "raw" / "candlestick_backtest" / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"{symbol}_{timeframe_label}.csv"

    if cache_path.exists() and not force_refresh:
        return pd.read_csv(cache_path, parse_dates=["time"])

    import MetaTrader5 as mt5
    from datetime import datetime, timezone
    tf_const = {"M15": mt5.TIMEFRAME_M15, "H1": mt5.TIMEFRAME_H1,
                "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1}[timeframe_label]
    print(f"    [i] Fetching {symbol} {timeframe_label} from MT5 (from {start_year})...")
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    mt5.symbol_select(symbol, True)
    rates = mt5.copy_rates_range(symbol, tf_const, datetime(start_year, 1, 1, tzinfo=timezone.utc), datetime.now(timezone.utc))
    mt5.shutdown()
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No {timeframe_label} history returned for {symbol}")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df[["time", "open", "high", "low", "close"]]
    df.to_csv(cache_path, index=False)
    print(f"    [OK] {symbol} {timeframe_label}: {len(df)} bars, {df['time'].min()} -> {df['time'].max()} -> {cache_path}")
    return df


def candle_parts(o, h, l, c):
    top = np.maximum(o, c)
    bot = np.minimum(o, c)
    body = top - bot
    upper_wick = h - top
    lower_wick = bot - l
    rng = h - l
    bull = c > o
    return body, upper_wick, lower_wick, rng, bull


def detect_patterns(df):
    """Mirrors DAI_Candlesticks.mq5's DetectPatternAt() priority order
    (outside candle -> 3-candle -> 2-candle -> 1-candle, first match
    wins) and each individual pattern's shape logic, adapted from the
    MQL5 series-indexed (newest-first, i/i+1/i+2 = current/older/oldest)
    convention to this forward-time array's (idx/idx-1/idx-2 =
    current/older/oldest) convention."""
    o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    n = len(df)
    body, uw, lw, rng, bull = candle_parts(o, h, l, c)
    ctx_ema = df["close"].ewm(span=TREND_CONTEXT_EMA_PERIOD, adjust=False).mean().to_numpy()

    names = np.full(n, "", dtype=object)
    dirs = np.zeros(n, dtype=int)   # +1 bull, -1 bear, 0 = none/neutral (still named, dir=0)

    def parts(i):
        return body[i], uw[i], lw[i], rng[i], bull[i]

    for i in range(n):
        if rng[i] <= 0:
            continue
        name, direction = "", 0

        # --- Outside candle (checked first, matches MQL5 priority) ---
        if i - OUTSIDE_CANDLE_LOOKBACK >= 0:
            prev_hi = np.maximum(o[i - OUTSIDE_CANDLE_LOOKBACK:i], c[i - OUTSIDE_CANDLE_LOOKBACK:i]).max()
            prev_lo = np.minimum(o[i - OUTSIDE_CANDLE_LOOKBACK:i], c[i - OUTSIDE_CANDLE_LOOKBACK:i]).min()
            body_lo, body_hi = min(o[i], c[i]), max(o[i], c[i])
            close_pos = (c[i] - l[i]) / rng[i]
            if body_lo > prev_hi and close_pos >= (1.0 - RANGE_POSITION_THRESHOLD):
                name, direction = "Bullish Outside Candle", 1
            elif body_hi < prev_lo and close_pos <= RANGE_POSITION_THRESHOLD:
                name, direction = "Bearish Outside Candle", -1

        # --- 3-candle (i=current, i-1=middle, i-2=oldest) ---
        if not name and i - 2 >= 0:
            b0, uw0, lw0, r0, bl0 = parts(i)
            b1, uw1, lw1, r1, bl1 = parts(i - 1)
            b2, uw2, lw2, r2, bl2 = parts(i - 2)
            if r0 > 0 and r1 > 0 and r2 > 0:
                top2, bot2 = max(o[i - 2], c[i - 2]), min(o[i - 2], c[i - 2])
                mid2 = (top2 + bot2) / 2.0
                if (not bl2) and b1 <= DOJI_BODY_MAX_FRACTION * r1 * 3.0 and bl0 and c[i] > mid2:
                    name, direction = "Morning Star", 1
                elif bl2 and b1 <= DOJI_BODY_MAX_FRACTION * r1 * 3.0 and (not bl0) and c[i] < mid2:
                    name, direction = "Evening Star", -1
                elif bl2 and bl1 and bl0 and c[i - 1] > c[i - 2] and c[i] > c[i - 1] \
                        and min(o[i - 2], c[i - 2]) < o[i - 1] < max(o[i - 2], c[i - 2]) \
                        and min(o[i - 1], c[i - 1]) < o[i] < max(o[i - 1], c[i - 1]):
                    name, direction = "Three White Soldiers", 1
                elif (not bl2) and (not bl1) and (not bl0) and c[i - 1] < c[i - 2] and c[i] < c[i - 1] \
                        and min(o[i - 2], c[i - 2]) < o[i - 1] < max(o[i - 2], c[i - 2]) \
                        and min(o[i - 1], c[i - 1]) < o[i] < max(o[i - 1], c[i - 1]):
                    name, direction = "Three Black Crows", -1
                else:
                    top1, bot1 = max(o[i - 1], c[i - 1]), min(o[i - 1], c[i - 1])
                    harami = (top1 <= top2 and bot1 >= bot2 and bl1 != bl2)
                    engulf = (top1 >= top2 and bot1 <= bot2 and bl1 != bl2 and (top1 - bot1) > (top2 - bot2))
                    if harami and (not bl2) and bl1 and bl0 and c[i] > o[i - 2]:
                        name, direction = "Three Inside Up", 1
                    elif harami and bl2 and (not bl1) and (not bl0) and c[i] < o[i - 2]:
                        name, direction = "Three Inside Down", -1
                    elif engulf and (not bl2) and bl1 and bl0 and c[i] > c[i - 1]:
                        name, direction = "Three Outside Up", 1
                    elif engulf and bl2 and (not bl1) and (not bl0) and c[i] < c[i - 1]:
                        name, direction = "Three Outside Down", -1

        # --- 2-candle (i=current/newer, i-1=older) ---
        if not name and i - 1 >= 0:
            b0, uw0, lw0, r0, bl0 = parts(i)
            b1, uw1, lw1, r1, bl1 = parts(i - 1)
            if r0 > 0 and r1 > 0:
                top0, bot0 = max(o[i], c[i]), min(o[i], c[i])
                top1, bot1 = max(o[i - 1], c[i - 1]), min(o[i - 1], c[i - 1])
                if bl0 and (not bl1) and top0 >= top1 and bot0 <= bot1 and b0 > b1:
                    name, direction = "Bullish Engulfing", 1
                elif (not bl0) and bl1 and top0 >= top1 and bot0 <= bot1 and b0 > b1:
                    name, direction = "Bearish Engulfing", -1
                elif top0 <= top1 and bot0 >= bot1 and b0 < b1 and bl0 != bl1:
                    name, direction = (("Harami Cross", 0) if b0 <= DOJI_BODY_MAX_FRACTION * r0
                                        else (("Bearish Harami" if bl1 else "Bullish Harami"), 0))
                else:
                    mid1 = (top1 + bot1) / 2.0
                    tol = min(0.1 * r0, 0.1 * r1)
                    if (not bl1) and bl0 and o[i] < l[i - 1] and mid1 < c[i] < top1:
                        name, direction = "Piercing Line", 1
                    elif bl1 and (not bl0) and o[i] > h[i - 1] and bot1 < c[i] < mid1:
                        name, direction = "Dark Cloud Cover", -1
                    elif abs(h[i] - h[i - 1]) <= tol and bl1 and not bl0:
                        name, direction = "Tweezer Top", -1
                    elif abs(l[i] - l[i - 1]) <= tol and not bl1 and bl0:
                        name, direction = "Tweezer Bottom", 1

        # --- 1-candle ---
        if not name:
            b, u, lo, r, bl_ = body[i], uw[i], lw[i], rng[i], bull[i]
            is_doji = b <= DOJI_BODY_MAX_FRACTION * r
            if is_doji:
                if lo >= DOJI_WICK_DOMINANCE_FRACTION * r and u <= (1 - DOJI_WICK_DOMINANCE_FRACTION) * r * 0.5:
                    name, direction = "Dragonfly Doji", 0
                elif u >= DOJI_WICK_DOMINANCE_FRACTION * r and lo <= (1 - DOJI_WICK_DOMINANCE_FRACTION) * r * 0.5:
                    name, direction = "Gravestone Doji", 0
                else:
                    name, direction = "Doji", 0
            elif b >= MARUBOZU_BODY_MIN_FRACTION * r:
                name, direction = (("Bullish Marubozu", 1) if bl_ else ("Bearish Marubozu", -1))
            else:
                have_ctx = i < len(ctx_ema) and ctx_ema[i] > 0
                down_ctx = have_ctx and c[i] < ctx_ema[i]
                up_ctx = have_ctx and c[i] > ctx_ema[i]
                hammer_shape = lo >= HAMMER_WICK_MULTIPLE * b and u <= HAMMER_OPPOSITE_WICK_MAX_FRACTION * b
                star_shape = u >= HAMMER_WICK_MULTIPLE * b and lo <= HAMMER_OPPOSITE_WICK_MAX_FRACTION * b
                if hammer_shape and down_ctx:
                    name, direction = "Hammer", 1
                elif hammer_shape and up_ctx:
                    name, direction = "Hanging Man", -1
                elif star_shape and down_ctx:
                    name, direction = "Inverted Hammer", 1
                elif star_shape and up_ctx:
                    name, direction = "Shooting Star", -1
                else:
                    pin_bull = lo >= PINBAR_WICK_MULTIPLE * b and lo >= PINBAR_WICK_RANGE_FRACTION * r
                    pin_bear = u >= PINBAR_WICK_MULTIPLE * b and u >= PINBAR_WICK_RANGE_FRACTION * r
                    if pin_bull:
                        name, direction = "Bullish Pin Bar", 1
                    elif pin_bear:
                        name, direction = "Bearish Pin Bar", -1
                    elif b <= SPINNING_TOP_BODY_MAX_FRACTION * r and u >= b and lo >= b:
                        name, direction = "Spinning Top", 0

        names[i] = name
        dirs[i] = direction

    df = df.copy()
    df["pattern"] = names
    df["direction"] = dirs
    df["pattern_span"] = [PATTERN_SPAN.get(n, 1) for n in names]
    return df


# How many candles each pattern's own shape actually spans -- a fixed property of the
# pattern TYPE (not the specific instance), used by the realistic trade simulator below
# to place a structural stop at the genuine low/high of the pattern's own formation,
# not an arbitrary single bar. Three-candle and outside-candle patterns need the wider
# window; everything else is 1 or 2.
PATTERN_SPAN = {
    "Bullish Outside Candle": OUTSIDE_CANDLE_LOOKBACK + 1, "Bearish Outside Candle": OUTSIDE_CANDLE_LOOKBACK + 1,
    "Morning Star": 3, "Evening Star": 3, "Three White Soldiers": 3, "Three Black Crows": 3,
    "Three Inside Up": 3, "Three Inside Down": 3, "Three Outside Up": 3, "Three Outside Down": 3,
    "Bullish Engulfing": 2, "Bearish Engulfing": 2, "Harami Cross": 2, "Bullish Harami": 2, "Bearish Harami": 2,
    "Piercing Line": 2, "Dark Cloud Cover": 2, "Tweezer Top": 2, "Tweezer Bottom": 2,
}


def add_swing_sr_flag(df):
    """5-bar fractal swing highs/lows (SR_SWING_WING), NO LOOKAHEAD -- a
    swing point at bar k is only usable for bars AFTER k+wing has closed
    (the same real-time-availability discipline every other event source
    in this project follows). Flags each pattern bar as near_favorable_sr
    if its close sits within SR_PROXIMITY_ATR_FRACTION x ATR of a swing
    low (for a bullish pattern) or swing high (for a bearish pattern)
    known as of that bar."""
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    n = len(df)
    wing = SR_SWING_WING

    tr = np.maximum(df["high"] - df["low"],
                     np.maximum((df["high"] - df["close"].shift()).abs(), (df["low"] - df["close"].shift()).abs()))
    atr = tr.rolling(ATR_PERIOD).mean().to_numpy()

    is_swing_high = np.zeros(n, dtype=bool)
    is_swing_low = np.zeros(n, dtype=bool)
    for k in range(wing, n - wing):
        if h[k] == max(h[k - wing:k + wing + 1]):
            is_swing_high[k] = True
        if l[k] == min(l[k - wing:k + wing + 1]):
            is_swing_low[k] = True
    # a swing at k is only KNOWN as of bar k+wing (needs `wing` future bars closed to confirm)
    known_high_at = np.full(n, False)
    known_low_at = np.full(n, False)

    near_favorable = np.zeros(n, dtype=bool)
    active_highs, active_lows = [], []
    for i in range(n):
        confirm_idx = i - wing
        if confirm_idx >= wing:
            if is_swing_high[confirm_idx]:
                active_highs.append(h[confirm_idx])
                if len(active_highs) > 20:
                    active_highs.pop(0)
            if is_swing_low[confirm_idx]:
                active_lows.append(l[confirm_idx])
                if len(active_lows) > 20:
                    active_lows.pop(0)
        a = atr[i]
        if a and a > 0 and df["direction"].iloc[i] != 0:
            tol = SR_PROXIMITY_ATR_FRACTION * a
            if df["direction"].iloc[i] == 1 and active_lows:
                near_favorable[i] = min(abs(c[i] - lvl) for lvl in active_lows) <= tol
            elif df["direction"].iloc[i] == -1 and active_highs:
                near_favorable[i] = min(abs(c[i] - lvl) for lvl in active_highs) <= tol

    df = df.copy()
    df["near_favorable_sr"] = near_favorable
    return df


def add_forward_returns(df):
    for hbars in HORIZONS_BARS:
        df[f"fwd_{hbars}b_pct"] = (df["close"].shift(-hbars) - df["close"]) / df["close"] * 100
    return df


def scan_patterns(df, symbol, timeframe_label):
    """Excess-t-stat screen, same discipline as pattern_scanner.py --
    every named pattern x direction x SR-proximity split x horizon,
    scored against the symbol/timeframe's own unconditional baseline."""
    results = []
    baselines = {h: (df[f"fwd_{h}b_pct"].mean(), df[f"fwd_{h}b_pct"].std(ddof=1)) for h in HORIZONS_BARS}

    pattern_names = sorted(p for p in df["pattern"].unique() if p)
    for pname in pattern_names:
        for sr_split, sr_label in ((None, "any"), (True, "near_SR"), (False, "away_from_SR")):
            sub = df[df["pattern"] == pname]
            if sr_split is not None:
                sub = sub[sub["near_favorable_sr"] == sr_split]
            for hbars in HORIZONS_BARS:
                moves = sub[f"fwd_{hbars}b_pct"].dropna()
                n = len(moves)
                if n < MIN_SAMPLE:
                    continue
                mean, std = moves.mean(), moves.std(ddof=1)
                if std == 0 or np.isnan(std):
                    continue
                base_mean, base_std = baselines[hbars]
                excess = mean - base_mean
                excess_t = excess / (std / np.sqrt(n))
                win_rate = (np.sign(moves) == np.sign(mean)).mean() if mean != 0 else np.nan
                results.append({
                    "symbol": symbol, "timeframe": timeframe_label, "pattern": pname, "sr_filter": sr_label,
                    "horizon_bars": hbars, "n": n, "mean_pct": round(mean, 4),
                    "baseline_mean_pct": round(base_mean, 4), "excess_mean_pct": round(excess, 4),
                    "win_rate": round(win_rate, 3), "excess_t_stat": round(excess_t, 2),
                })
    return pd.DataFrame(results)


def simulate_backtest(df, symbol, pattern, direction, sr_filter, hold_bars, label):
    """Bar-indexed one-position-at-a-time simulation -- same methodology
    as event_pattern_backtest.py (cost-adjusted, buy-and-hold benchmark,
    half-split consistency), adapted to bar indices since intraday
    patterns can recur many times within one calendar day."""
    trig = df[df["pattern"] == pattern]
    if sr_filter is not None:
        trig = trig[trig["near_favorable_sr"] == sr_filter]
    trig_idx = trig.index.to_numpy()

    closes = df["close"].to_numpy()
    cost_pct = ROUND_TRIP_COST_PCT.get(symbol, 0.05)
    equity = STARTING_EQUITY
    equity_curve = [equity]
    trades = []
    blocked_until = -1

    for idx in trig_idx:
        if idx <= blocked_until or idx + hold_bars >= len(closes):
            continue
        entry, exit_ = closes[idx], closes[idx + hold_bars]
        raw_pct = (exit_ - entry) / entry * 100 * direction
        net_pct = raw_pct - cost_pct
        stake = equity * POSITION_FRACTION
        pnl = stake * (net_pct / 100)
        equity += pnl
        trades.append({"entry_idx": idx, "exit_idx": idx + hold_bars, "net_pct": net_pct, "pnl": pnl})
        equity_curve.append(equity)
        blocked_until = idx + hold_bars

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        return {"pattern": label, "trades": 0}

    total_return_pct = round((equity - STARTING_EQUITY) / STARTING_EQUITY * 100, 2)
    win_rate = round((trades_df["net_pct"] > 0).mean(), 3)
    peak = STARTING_EQUITY
    max_dd = 0.0
    for eq in equity_curve:
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100)

    first_idx, last_idx = trig_idx.min(), min(trig_idx.max() + hold_bars, len(closes) - 1)
    bh_pct = round((closes[last_idx] - closes[first_idx]) / closes[first_idx] * 100, 2)

    mid = len(trades_df) // 2
    consistent = None
    if len(trades_df) >= 10:
        f_mean = trades_df["net_pct"].iloc[:mid].mean()
        s_mean = trades_df["net_pct"].iloc[mid:].mean()
        consistent = bool((f_mean > 0) == (s_mean > 0))

    return {
        "pattern": label, "trades": len(trades_df), "win_rate": win_rate,
        "avg_net_pct": round(trades_df["net_pct"].mean(), 4), "strategy_return_pct": total_return_pct,
        "strategy_max_dd_pct": round(max_dd, 2), "buy_and_hold_pct": bh_pct,
        "beats_buy_and_hold": total_return_pct > bh_pct, "consistent_both_halves": consistent,
    }


# =====================================================================
# REALISTIC trade simulation (2026-08-18) -- direct response to the
# user's methodology critique of simulate_backtest() above: a fixed
# N-bar hold is not what any real trade would do, and the earlier
# hold-sensitivity check (win rate nearly DOUBLED between a 1-bar and a
# 6-bar hold on every pattern tested) proved the point empirically --
# real, not noise, and a genuine risk that some pattern sitting closer
# to breakeven could flip sign purely from an arbitrary hold-length
# choice. This engine replaces "exit N bars later regardless" with an
# actual stop-loss and take-profit, checked bar-by-bar, exactly the way
# a real trade would be managed.
# =====================================================================
ATR_FLOOR_MULTIPLE = 1.0     # minimum stop distance, in ATR -- same "unrealistic tight
                               # stop causes whipsaw death" lesson this project already
                               # learned once (EMA-cross backtest v2's 25-pip broker floor)
MAX_HOLD_BARS = 50            # time-stop backstop, not the primary exit
TRAIL_ATR_MULTIPLE = 1.5
BREAKEVEN_AT_R = 1.0          # move stop to breakeven once price has moved this many R in favor

EXIT_STYLES = ("R1.5", "R2.0", "SR_TARGET", "TRAILING")


def compute_atr_series(df, period=ATR_PERIOD):
    tr = np.maximum(df["high"] - df["low"],
                     np.maximum((df["high"] - df["close"].shift()).abs(), (df["low"] - df["close"].shift()).abs()))
    return tr.rolling(period).mean().to_numpy()


def known_swing_levels_per_bar(df, wing=SR_SWING_WING):
    """Like add_swing_sr_flag's internal scan, but returns the actual
    level LISTS known as of each bar (no lookahead -- a swing at index k
    is only known once bar k+wing has closed), so the realistic
    simulator can pick "nearest favorable level" as a real take-profit
    target, not just a boolean proximity flag."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    is_swing_high = np.zeros(n, dtype=bool)
    is_swing_low = np.zeros(n, dtype=bool)
    for k in range(wing, n - wing):
        if h[k] == max(h[k - wing:k + wing + 1]):
            is_swing_high[k] = True
        if l[k] == min(l[k - wing:k + wing + 1]):
            is_swing_low[k] = True

    known_highs_at, known_lows_at = [None] * n, [None] * n
    active_highs, active_lows = [], []
    for i in range(n):
        confirm_idx = i - wing
        if confirm_idx >= wing:
            if is_swing_high[confirm_idx]:
                active_highs.append(h[confirm_idx])
                if len(active_highs) > 20: active_highs.pop(0)
            if is_swing_low[confirm_idx]:
                active_lows.append(l[confirm_idx])
                if len(active_lows) > 20: active_lows.pop(0)
        known_highs_at[i] = list(active_highs)
        known_lows_at[i] = list(active_lows)
    return known_highs_at, known_lows_at


def _nearest_favorable_level(levels, entry_price, direction):
    """Nearest known swing level on the PROFITABLE side of entry --
    above for a long, below for a short. None if none exists yet."""
    if direction == 1:
        candidates = [lv for lv in levels if lv > entry_price]
        return min(candidates) if candidates else None
    else:
        candidates = [lv for lv in levels if lv < entry_price]
        return max(candidates) if candidates else None


def simulate_one_realistic_trade(o, h, l, c, entry_idx, direction, stop_distance, exit_style,
                                  atr_series, known_highs, known_lows, cost_pct):
    """Bar-by-bar walk-forward from entry_idx (entry fills at THIS bar's
    open -- the bar immediately after the pattern closed). Checks stop
    THEN target each bar (if both would trigger within the same bar,
    the stop is assumed to have been hit first -- the conservative
    assumption, stated plainly since OHLC data can't actually prove
    intrabar sequencing). TRAILING moves to breakeven at BREAKEVEN_AT_R,
    then trails by TRAIL_ATR_MULTIPLE x ATR off the running favorable
    extreme. Falls back to a time-stop at MAX_HOLD_BARS if neither the
    stop nor the target is ever hit."""
    n = len(c)
    entry_price = o[entry_idx]
    sl = entry_price - stop_distance if direction == 1 else entry_price + stop_distance

    if exit_style == "R1.5":
        tp = entry_price + 1.5 * stop_distance if direction == 1 else entry_price - 1.5 * stop_distance
    elif exit_style == "R2.0":
        tp = entry_price + 2.0 * stop_distance if direction == 1 else entry_price - 2.0 * stop_distance
    elif exit_style == "SR_TARGET":
        tp = _nearest_favorable_level(known_lows if direction == -1 else known_highs, entry_price, direction)
        if tp is None:   # no known level to target yet -- fall back to 2R rather than skip the trade
            tp = entry_price + 2.0 * stop_distance if direction == 1 else entry_price - 2.0 * stop_distance
    elif exit_style == "TRAILING":
        tp = None   # no fixed target -- managed entirely by the trailing stop below
    else:
        raise ValueError(exit_style)

    favorable_extreme = entry_price
    moved_to_breakeven = False
    for j in range(entry_idx, min(entry_idx + MAX_HOLD_BARS, n)):
        atr_j = atr_series[j] if j < len(atr_series) else np.nan
        stop_hit = (l[j] <= sl) if direction == 1 else (h[j] >= sl)
        target_hit = (tp is not None) and ((h[j] >= tp) if direction == 1 else (l[j] <= tp))

        if stop_hit:
            raw_pct = (sl - entry_price) / entry_price * 100 * direction
            return {"exit_idx": j, "exit_reason": "stop", "raw_pct": raw_pct, "net_pct": raw_pct - cost_pct}
        if target_hit:
            raw_pct = (tp - entry_price) / entry_price * 100 * direction
            return {"exit_idx": j, "exit_reason": "target", "raw_pct": raw_pct, "net_pct": raw_pct - cost_pct}

        if exit_style == "TRAILING" and not np.isnan(atr_j):
            favorable_extreme = max(favorable_extreme, h[j]) if direction == 1 else min(favorable_extreme, l[j])
            r_moved = abs(favorable_extreme - entry_price) / stop_distance
            if not moved_to_breakeven and r_moved >= BREAKEVEN_AT_R:
                moved_to_breakeven = True
                sl = entry_price
            if moved_to_breakeven:
                trail_sl = favorable_extreme - TRAIL_ATR_MULTIPLE * atr_j if direction == 1 else favorable_extreme + TRAIL_ATR_MULTIPLE * atr_j
                sl = max(sl, trail_sl) if direction == 1 else min(sl, trail_sl)

    # time-stop -- neither hit within MAX_HOLD_BARS, close at the last checked bar's close
    exit_j = min(entry_idx + MAX_HOLD_BARS, n) - 1
    raw_pct = (c[exit_j] - entry_price) / entry_price * 100 * direction
    return {"exit_idx": exit_j, "exit_reason": "time_stop", "raw_pct": raw_pct, "net_pct": raw_pct - cost_pct}


def run_realistic_backtest(df, symbol, pattern, direction, exit_style, label=None):
    """Same one-position-at-a-time, cost-adjusted, buy-and-hold-benchmarked,
    half-split-consistency methodology as simulate_backtest(), but with a
    real structural stop (ATR-floored) and one of EXIT_STYLES as the
    take-profit/management rule, instead of an arbitrary fixed-bar hold."""
    o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    atr_series = compute_atr_series(df)
    span_by_idx = df["pattern_span"].to_numpy()
    trig_idx = df.index[df["pattern"] == pattern].to_numpy()
    label = label or f"{symbol} {pattern} ({exit_style})"

    known_highs, known_lows = None, None
    if exit_style == "SR_TARGET":
        known_highs, known_lows = known_swing_levels_per_bar(df)

    cost_pct = ROUND_TRIP_COST_PCT.get(symbol, 0.05)
    equity = STARTING_EQUITY
    equity_curve = [equity]
    trades = []
    blocked_until = -1

    for idx in trig_idx:
        entry_idx = idx + 1
        if entry_idx <= blocked_until or entry_idx >= len(c) - 1:
            continue
        span = max(1, int(span_by_idx[idx]))
        window_lo = max(0, idx - span + 1)
        structural_extreme = l[window_lo:idx + 1].min() if direction == 1 else h[window_lo:idx + 1].max()
        atr_here = atr_series[idx] if not np.isnan(atr_series[idx]) else (h[idx] - l[idx])
        raw_dist = (o[entry_idx] - structural_extreme) if direction == 1 else (structural_extreme - o[entry_idx])
        stop_distance = max(raw_dist, ATR_FLOOR_MULTIPLE * atr_here)
        if stop_distance <= 0:
            continue

        kh = known_highs[idx] if known_highs is not None else None
        kl = known_lows[idx] if known_lows is not None else None
        result = simulate_one_realistic_trade(o, h, l, c, entry_idx, direction, stop_distance, exit_style,
                                               atr_series, kh, kl, cost_pct)

        stake = equity * POSITION_FRACTION
        pnl = stake * (result["net_pct"] / 100)
        equity += pnl
        trades.append({"entry_idx": entry_idx, "exit_idx": result["exit_idx"], "exit_reason": result["exit_reason"],
                        "net_pct": result["net_pct"], "pnl": pnl})
        equity_curve.append(equity)
        blocked_until = result["exit_idx"]

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        return {"pattern": label, "exit_style": exit_style, "trades": 0}

    total_return_pct = round((equity - STARTING_EQUITY) / STARTING_EQUITY * 100, 2)
    win_rate = round((trades_df["net_pct"] > 0).mean(), 3)
    peak, max_dd = STARTING_EQUITY, 0.0
    for eq in equity_curve:
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100)

    first_idx, last_idx = int(trades_df["entry_idx"].min()), min(int(trades_df["exit_idx"].max()), len(c) - 1)
    bh_pct = round((c[last_idx] - c[first_idx]) / c[first_idx] * 100, 2)

    mid = len(trades_df) // 2
    consistent = None
    if len(trades_df) >= 10:
        f_mean = trades_df["net_pct"].iloc[:mid].mean()
        s_mean = trades_df["net_pct"].iloc[mid:].mean()
        consistent = bool((f_mean > 0) == (s_mean > 0))

    exit_counts = trades_df["exit_reason"].value_counts(normalize=True).round(3).to_dict()

    return {
        "pattern": label, "exit_style": exit_style, "trades": len(trades_df), "win_rate": win_rate,
        "avg_net_pct": round(trades_df["net_pct"].mean(), 4), "strategy_return_pct": total_return_pct,
        "strategy_max_dd_pct": round(max_dd, 2), "buy_and_hold_pct": bh_pct,
        "beats_buy_and_hold": total_return_pct > bh_pct, "consistent_both_halves": consistent,
        "pct_hit_stop": exit_counts.get("stop", 0.0), "pct_hit_target": exit_counts.get("target", 0.0),
        "pct_time_stop": exit_counts.get("time_stop", 0.0),
    }


def run_symbol_timeframe(symbol, timeframe_label, force_refresh=False):
    raw = load_mt5_bars(symbol, timeframe_label, force_refresh=force_refresh)
    tagged = detect_patterns(raw)
    tagged = add_swing_sr_flag(tagged)
    tagged = add_forward_returns(tagged)
    scan = scan_patterns(tagged, symbol, timeframe_label)
    return tagged, scan


BULLISH_PATTERNS = {"Piercing Line", "Morning Star", "Three White Soldiers", "Bullish Marubozu",
                     "Bullish Outside Candle", "Three Inside Up", "Tweezer Bottom", "Bullish Engulfing",
                     "Bullish Pin Bar", "Hammer", "Inverted Hammer", "Three Outside Up"}
BEARISH_PATTERNS = {"Evening Star", "Three Black Crows", "Bearish Marubozu", "Bearish Outside Candle",
                     "Three Inside Down", "Tweezer Top", "Bearish Engulfing", "Bearish Pin Bar",
                     "Hanging Man", "Shooting Star", "Three Outside Down", "Dark Cloud Cover"}


def textbook_sign(pattern_name):
    if pattern_name in BULLISH_PATTERNS:
        return 1
    if pattern_name in BEARISH_PATTERNS:
        return -1
    return 0   # neutral/indecision patterns (Doji, Harami, Spinning Top...) have no directional trade to test


def run_full_backtest_sweep(scan_ranked_path, tagged_dir_by_symbol, min_trade_sample=100):
    """Runs the real cost-adjusted backtest (textbook direction) on EVERY
    pattern/timeframe/symbol combo the screen (scan_ranked_path) found with
    at least min_trade_sample occurrences -- not just a hand-picked subset.
    Per combo, picks the horizon (1/3/5 bars) with the largest |excess
    t-stat| among those clearing MIN_SAMPLE, using the 'any' S/R filter
    (this tests whether the pattern's OWN textbook direction/label is
    trustworthy, which is what the indicator's arrow color actually
    claims -- the S/R-proximity question is answered separately by the
    near_SR vs away_from_SR comparison already in the module docstring's
    companion analysis). tagged_dir_by_symbol maps a symbol to the folder
    holding its candlestick_tagged_<symbol>_<tf>.csv files (the shared
    Data Library location by default, see run_symbol_timeframe/__main__)."""
    scan = pd.read_csv(scan_ranked_path)
    sub = scan[(scan["sr_filter"] == "any") & (scan["n"] >= min_trade_sample)]
    idx = sub.groupby(["symbol", "timeframe", "pattern"])["excess_t_stat"].apply(lambda s: s.abs().idxmax())
    candidates = sub.loc[idx]
    candidates = candidates[candidates["pattern"].apply(textbook_sign) != 0]

    results = []
    cache = {}
    for _, row in candidates.iterrows():
        symbol, tf, pattern, hold = row["symbol"], row["timeframe"], row["pattern"], int(row["horizon_bars"])
        key = (symbol, tf)
        if key not in cache:
            cache[key] = pd.read_csv(Path(tagged_dir_by_symbol[symbol]) / f"candlestick_tagged_{symbol}_{tf}.csv")
        direction = textbook_sign(pattern)
        label = f"{symbol} {tf} {pattern} ({'LONG' if direction == 1 else 'SHORT'}, {hold}b)"
        r = simulate_backtest(cache[key], symbol, pattern, direction, None, hold, label)
        r.update({"symbol": symbol, "timeframe": tf, "pattern_name": pattern, "hold_bars": hold})
        results.append(r)
    return pd.DataFrame(results)


def validated_pattern_timeframes(full_backtest_df, min_win_rate=0.52, min_trades=50):
    """The gate DAI_Candlesticks.mq5 v1.02's PatternValidatedAtTimeframe()
    is hardcoded from -- a pattern/timeframe combo is validated if it
    cleared win rate > min_win_rate, positive average net %, consistent
    sign across both halves of the trade sequence, on a real sample."""
    df = full_backtest_df.dropna(subset=["trades"])
    good = df[(df["win_rate"] > min_win_rate) & (df["avg_net_pct"] > 0)
              & (df["consistent_both_halves"] == True) & (df["trades"] >= min_trades)]  # noqa: E712
    return good[["pattern_name", "timeframe"]].drop_duplicates().sort_values(["timeframe", "pattern_name"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["EURUSD", "GOLD"])
    parser.add_argument("--timeframes", nargs="+", default=["M15", "H1", "H4", "D1"])
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    lib_root = find_data_library_root()
    all_scans = []
    for symbol in args.symbols:
        for tf in args.timeframes:
            print(f"\n=== {symbol} {tf} ===")
            tagged, scan = run_symbol_timeframe(symbol, tf, force_refresh=args.refresh)
            all_scans.append(scan)
            # Full per-bar tagged output is large (tens of MB at M15) -- lives in the shared
            # library, same "bulk data doesn't belong in the git repo" convention as every
            # other raw/derived price series in this project, NOT in data/alt_data/correlated/
            # (that folder is for small, genuinely reviewable summary outputs only).
            tagged_dir = (lib_root / "raw" / "candlestick_backtest" / symbol) if lib_root else DATA_DIR
            tagged_dir.mkdir(parents=True, exist_ok=True)
            tagged.to_csv(tagged_dir / f"candlestick_tagged_{symbol}_{tf}.csv", index=False)

    ranked = pd.concat(all_scans, ignore_index=True)
    ranked["abs_excess_t"] = ranked["excess_t_stat"].abs()
    ranked = ranked.sort_values("abs_excess_t", ascending=False).drop(columns=["abs_excess_t"])
    out_path = DATA_DIR / "candlestick_pattern_scan_ranked.csv"
    ranked.to_csv(out_path, index=False)
    print(f"\n[OK] {len(ranked)} candidate(s) scanned (min sample {MIN_SAMPLE}) -> {out_path}")
    print(ranked.head(40).to_string(index=False))
