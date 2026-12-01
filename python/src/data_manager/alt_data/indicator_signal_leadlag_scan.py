"""
Indicator cross-signal lead-lag scan: EURUSD / GBPUSD / EURGBP, run at the
user's request 2026-08-11 ("would common indicators like MA crosses or
stochastic oscillators appearing first on one pair be usable to enter
quicker on another, correlated pair?").

Distinct from triangular_correlation_scan.py's Q3 (which tested raw RETURN
cross-correlation between these same three pairs and found no lead-lag echo
beyond the instantaneous relationship): this tests DERIVED, EVENT-BASED
signals instead -- an EMA20/50 cross and a Stochastic(14,3,3) overbought/
oversold cross, the two most common retail entry triggers (same EMA
periods DAI_GaugeDashboard/InstitutionalCandle already use, same Stochastic
defaults MT5 ships with). Even when raw returns show no lag, two
correlated-but-not-identical price paths can still fire the SAME indicator
event at slightly different minutes just from each symbol's own noise --
that's a genuinely different question from the returns test and worth
checking on its own terms, not assumed answered by the earlier null.

Two honest questions per pair-combination x indicator x signal direction:

  1) Does pair A's signal predict pair B's matching signal (SAME direction
     for positively-correlated pairs, OPPOSITE for negatively-correlated
     ones -- GBPUSD/EURGBP move inversely) firing soon after, at a rate
     above what an empirical CIRCULAR-SHIFT baseline produces by chance
     alone? (Not a naive Poisson guess -- an actual reshuffled-event null
     that preserves each event series' own count and clustering.)

  2) If so, does trading B off A's cue ALONE actually make money -- B's own
     UNCONDITIONAL price move over a fixed window_min-minute horizon
     starting at A's event time, direction-signed, full stop. Deliberately
     NOT conditioned on B's own indicator ever confirming a matching signal
     -- an earlier draft of this script measured B's return only up to its
     own matched cross, which is a selection-effect trap (conditioning on
     "B will also cross soon" means conditioning on the very price move
     that MECHANICALLY causes that cross -- an EMA can't cross bullish
     without price having already risen -- which tautologically looks like
     a "predicted" move but isn't something actionable before B's own raw
     price already showed it). Also runs a same-pair control (does B show
     similar continuation after its OWN cross, with no help from A at all)
     so a real cross-pair effect can be told apart from ordinary post-cross
     momentum that doesn't need a second instrument at all.

Tested on the same 2yr / ~681K-bar aligned M1 history as
triangular_correlation_scan.py (reuses its loader, extended for high/low).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))

YEARS_BACK = 2
SYMBOLS = ("EURUSD", "GBPUSD", "EURGBP")
EMA_FAST, EMA_SLOW = 20, 50            # same periods DAI_GaugeDashboard.mq5 / InstitutionalCandle.mq5 already use
STOCH_K, STOCH_SLOW, STOCH_D = 14, 3, 3  # MT5's own Stochastic defaults
STOCH_OVERSOLD, STOCH_OVERBOUGHT = 20, 80
WINDOWS_MIN = (15, 30, 60)
N_SHIFT_BASELINE = 20
MIN_EVENTS = 30                        # floor before a hit-rate/return stat is even reported

# (pairA, pairB, sign) -- sign=+1 means "same direction" is the meaningful match
# (positively correlated), sign=-1 means "opposite direction" is the meaningful
# match (negatively correlated). Signs taken from triangular_correlation_scan.py's
# own measured contemporaneous correlations: EURUSD:GBPUSD +0.76, EURUSD:EURGBP
# +0.37, GBPUSD:EURGBP -0.27.
PAIR_COMBOS = [
    ("EURUSD", "GBPUSD", +1),
    ("EURUSD", "EURGBP", +1),
    ("GBPUSD", "EURGBP", -1),
]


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
        header=0, usecols=["date", "time", "high", "low", "close"],
    )
    raw["datetime"] = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M:%S")
    raw = raw.set_index("datetime").sort_index()
    return raw[["high", "low", "close"]]


def ema_cross_events(close):
    ema_f = close.ewm(span=EMA_FAST, adjust=False).mean()
    ema_s = close.ewm(span=EMA_SLOW, adjust=False).mean()
    diff = ema_f - ema_s
    prev = diff.shift(1)
    bull = (prev <= 0) & (diff > 0)
    bear = (prev >= 0) & (diff < 0)
    return bull.fillna(False), bear.fillna(False)


def stochastic_cross_events(high, low, close):
    lowest = low.rolling(STOCH_K).min()
    highest = high.rolling(STOCH_K).max()
    raw_k = 100 * (close - lowest) / (highest - lowest)
    k = raw_k.rolling(STOCH_SLOW).mean()
    d = k.rolling(STOCH_D).mean()
    diff = k - d
    prev = diff.shift(1)
    cross_up = (prev <= 0) & (diff > 0)
    cross_down = (prev >= 0) & (diff < 0)
    bull = (cross_up & (k.shift(1) < STOCH_OVERSOLD)).fillna(False)
    bear = (cross_down & (k.shift(1) > STOCH_OVERBOUGHT)).fillna(False)
    return bull, bear


def next_event_lag_bars(a_pos, b_pos, max_window_bars):
    """For each position in a_pos, the bar-distance to the NEXT position in
    b_pos strictly after it, and whether that distance is within the window."""
    idx = np.searchsorted(b_pos, a_pos, side="right")
    lag = np.full(len(a_pos), np.nan)
    valid = idx < len(b_pos)
    lag[valid] = b_pos[idx[valid]] - a_pos[valid]
    within = np.where(np.isnan(lag), False, lag <= max_window_bars)
    return lag, within, idx


def circular_shift_baseline(a_pos, b_bool_values, n_total, max_window_bars, n_shifts=N_SHIFT_BASELINE, rng=None):
    rng = rng or np.random.default_rng(20260811)
    hit_rates = []
    for _ in range(n_shifts):
        shift = int(rng.integers(n_total // 10, n_total - n_total // 10))
        shifted = np.roll(b_bool_values, shift)
        b_pos_shift = np.flatnonzero(shifted)
        if len(b_pos_shift) == 0:
            hit_rates.append(0.0)
            continue
        _, within, _ = next_event_lag_bars(a_pos, b_pos_shift, max_window_bars)
        hit_rates.append(within.mean())
    return float(np.mean(hit_rates)), float(np.std(hit_rates))


def t_stat_vs_zero(x):
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan, n
    mean = x.mean()
    std = x.std(ddof=1)
    if std == 0:
        return np.nan, n
    return mean / (std / np.sqrt(n)), n


def analyze(prices, sym_a, sym_b, sign, events_a, events_b, indicator_name, sig_dir):
    """events_a/events_b: (bull_bool, bear_bool) tuples for sym_a/sym_b. sig_dir is
    'bull' meaning A's BULL event is being matched against B's bull (sign=+1) or
    B's bear (sign=-1) event -- and symmetrically for 'bear'."""
    a_bull, a_bear = events_a
    b_bull, b_bear = events_b
    a_bool = a_bull if sig_dir == "bull" else a_bear
    if sign == +1:
        b_bool = b_bull if sig_dir == "bull" else b_bear
    else:
        b_bool = b_bear if sig_dir == "bull" else b_bull

    n_total = len(prices)
    a_pos = np.flatnonzero(a_bool.values)
    b_pos = np.flatnonzero(b_bool.values)
    log_close_b = np.log(prices[sym_b].values)

    rows = []
    for window_min in WINDOWS_MIN:  # 1 bar = 1 minute on M1
        lag, within, idx = next_event_lag_bars(a_pos, b_pos, window_min)
        n_a = len(a_pos)
        if n_a < MIN_EVENTS:
            continue
        hit_rate = within.mean()
        base_mean, base_std = circular_shift_baseline(a_pos, b_bool.values, n_total, window_min)
        excess = hit_rate - base_mean
        z = excess / base_std if base_std > 0 else np.nan

        n_matched = int(within.sum())
        median_lag = round(float(np.nanmedian(lag[within])), 1) if n_matched else np.nan

        # UNCONDITIONAL forward-return test: B's own price move over a FIXED horizon
        # starting from A's event time, regardless of whether/when B's own indicator
        # ever crosses. Deliberately NOT conditioned on a matching B event -- an
        # earlier version of this script measured B's return only up to its OWN
        # matched cross, which is a selection-effect trap: conditioning on "B also
        # crosses soon" means conditioning on the very price move that MECHANICALLY
        # causes that cross (an EMA can't cross bullish without price having already
        # risen), which tautologically looks like a "predicted" move but isn't
        # something actionable before B's own raw price already showed it (the own-
        # pair control check catches the same trap in same-pair form). This version
        # asks the honest question instead: given ONLY that A just crossed, what does
        # B's price do over the next window_min minutes, full stop.
        b_is_bull_type = (sign == +1 and sig_dir == "bull") or (sign == -1 and sig_dir == "bear")
        sign_mult = 1.0 if b_is_bull_type else -1.0
        valid_pos = a_pos[a_pos + window_min < n_total]
        fwd = (log_close_b[valid_pos + window_min] - log_close_b[valid_pos]) * sign_mult * 10000
        fwd_t, n_fwd = t_stat_vs_zero(fwd)
        mean_fwd_pips = float(np.nanmean(fwd)) if n_fwd > 0 else np.nan

        rows.append({
            "a_leads": sym_a, "b_follows": sym_b, "indicator": indicator_name, "signal": sig_dir,
            "window_min": window_min, "n_a_events": n_a,
            "hit_rate": round(hit_rate, 4), "baseline_hit_rate": round(base_mean, 4),
            "excess_hit_rate": round(excess, 4), "z_score": round(z, 2) if not np.isnan(z) else np.nan,
            "n_matched": n_matched, "median_lag_min_when_matched": median_lag,
            "b_unconditional_fwd_return_pips": round(mean_fwd_pips, 4) if not np.isnan(mean_fwd_pips) else np.nan,
            "fwd_return_t_stat": round(fwd_t, 2) if not np.isnan(fwd_t) else np.nan,
        })
    return rows


def main():
    print("=== Loading EURUSD / GBPUSD / EURGBP M1 OHLC ===")
    frames = {}
    for sym in SYMBOLS:
        df = load_m1_ohlc(sym)
        cutoff = df.index.max() - pd.DateOffset(years=YEARS_BACK)
        frames[sym] = df[df.index >= cutoff]

    aligned = pd.concat({sym: frames[sym] for sym in SYMBOLS}, axis=1).dropna()
    aligned.columns = [f"{sym}_{col}" for sym, col in aligned.columns]
    prices = pd.DataFrame({sym: aligned[f"{sym}_close"] for sym in SYMBOLS})
    print(f"Aligned M1 bars (last {YEARS_BACK}yr, all 3 pairs quoted): {len(prices)}")

    print("\n=== Computing EMA20/50 and Stochastic(14,3,3) cross events per symbol ===")
    ema_events, stoch_events = {}, {}
    for sym in SYMBOLS:
        ema_events[sym] = ema_cross_events(aligned[f"{sym}_close"])
        stoch_events[sym] = stochastic_cross_events(aligned[f"{sym}_high"], aligned[f"{sym}_low"], aligned[f"{sym}_close"])
        n_ema = int(ema_events[sym][0].sum() + ema_events[sym][1].sum())
        n_stoch = int(stoch_events[sym][0].sum() + stoch_events[sym][1].sum())
        print(f"  {sym}: {n_ema} EMA cross events, {n_stoch} qualifying Stochastic OB/OS cross events")

    all_rows = []
    for sym_a, sym_b, sign in PAIR_COMBOS:
        for a_dir, b_dir in ((sym_a, sym_b), (sym_b, sym_a)):
            for indicator_name, events_dict in (("EMA20/50 cross", ema_events), ("Stochastic OB/OS cross", stoch_events)):
                for sig_dir in ("bull", "bear"):
                    rows = analyze(prices, a_dir, b_dir, sign, events_dict[a_dir], events_dict[b_dir], indicator_name, sig_dir)
                    all_rows.extend(rows)

    result = pd.DataFrame(all_rows)
    result = result.sort_values("fwd_return_t_stat", key=lambda s: s.abs(), ascending=False)

    print("\n=== Full ranked results (by |t-stat| of B's unconditional forward return) ===")
    print(result.to_string(index=False))

    print("\n=== Control: does pair B show the SAME forward continuation after its OWN cross, unaided? ===")
    print("If B's own-cross forward return matches its cross-pair-triggered return above, watching a")
    print("correlated pair adds nothing beyond what's already visible on B's own chart.")
    control_rows = []
    for sym in SYMBOLS:
        log_close = np.log(prices[sym].values)
        n_total = len(prices)
        for indicator_name, events_dict in (("EMA20/50 cross", ema_events), ("Stochastic OB/OS cross", stoch_events)):
            bull, bear = events_dict[sym]
            for sig_dir, bool_series in (("bull", bull), ("bear", bear)):
                pos = np.flatnonzero(bool_series.values)
                for window_min in WINDOWS_MIN:
                    valid_pos = pos[pos + window_min < n_total]
                    if len(valid_pos) < MIN_EVENTS:
                        continue
                    fwd_ret = (log_close[valid_pos + window_min] - log_close[valid_pos]) * 10000
                    sign_mult = 1.0 if sig_dir == "bull" else -1.0
                    signed = fwd_ret * sign_mult
                    t, n = t_stat_vs_zero(signed)
                    control_rows.append({
                        "symbol": sym, "indicator": indicator_name, "signal": sig_dir, "window_min": window_min, "n": n,
                        "own_unconditional_fwd_return_pips": round(float(np.nanmean(signed)), 4),
                        "t_stat": round(t, 2) if not np.isnan(t) else np.nan,
                    })
    control_df = pd.DataFrame(control_rows)
    print(control_df.to_string(index=False))

    print("\n=== Verdict guide ===")
    print("z-score: how many baseline std-devs the real co-occurrence hit-rate exceeds an empirical")
    print("reshuffled null -- 'does A's signal really predict B's signal firing soon, beyond chance'.")
    print("fwd_return_t_stat / b_unconditional_fwd_return_pips: the ACTUAL tradeable question -- given")
    print("ONLY that A just crossed, does B's own price move the right direction over the next")
    print("window_min minutes, unconditionally (not waiting for B's own signal to confirm anything).")
    print("|t|>~2 with a pip-sized mean that CLEARS the ~0.8-1.2 pip typical spread (see")
    print("triangular_correlation_scan.py's spread readout) is what a real edge looks like. Compare")
    print("against the control table: if B's cross-pair-triggered forward return is no bigger than")
    print("its own unconditional post-cross return, A isn't adding anything real.")

    out_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "indicator_signal_leadlag_scan.csv", index=False)
    control_df.to_csv(out_dir / "indicator_signal_own_pair_control.csv", index=False)
    print(f"\n[OK] Written -> {out_dir / 'indicator_signal_leadlag_scan.csv'} and indicator_signal_own_pair_control.csv")


if __name__ == "__main__":
    main()
