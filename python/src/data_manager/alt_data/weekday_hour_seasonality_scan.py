"""
Tests the user's specific idea (2026-08-10): "a market may appear random
but going down to the hour timeframe on a weekly basis may show hidden
patterns -- like every 9am to noon GMT on every Wednesday over the last
two years, would market makers do things very similar at these times."

This is a genuinely DIFFERENT hypothesis from what microstructure_pattern_
scanner.py's scan_temporal() already tested -- that scanner checks
hour-of-day and day-of-week as SEPARATE, marginal effects (does Wednesday
alone show a pattern, does 9am alone show a pattern). This scans every
(weekday, 3-hour GMT window) INTERACTION -- does Wednesday SPECIFICALLY at
9-12 show something neither Wednesday alone nor 9-12 alone would reveal.

Deliberately scans the FULL 7-weekday x 8-window grid (56 candidates), not
just the user's Wednesday 9-12 guess in isolation -- testing only the one
hand-picked candidate and reporting it if it looks good would be cherry-
picking; screening the whole grid and reporting the user's specific guess's
rank within it is the same "which of everything you tried actually stood
out" discipline as every other scan in this project (see Deflated Sharpe's
trial-count correction for the ML side of the same idea).

Same statistical discipline as pattern_scanner.py / microstructure_
pattern_scanner.py throughout: excess vs. the asset's own unconditional
baseline over the SAME window length, hard minimum-occurrence floor,
ranked by t-stat not raw magnitude. A "significant" result here is still
just phase 1 -- a raw scan, not a backtest. Realistic costs (spread) are
NOT applied in this pass; anything that clears the statistical bar needs
the same cost-aware backtest treatment temporal_anomaly_backtest.py gave
the last two candidates from this scanning family before being believed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

MIN_OCCURRENCES = 30      # weekly-frequency samples are inherently much rarer than
                           # M1-scale ones -- 2yrs of one weekday gives ~104 occurrences,
                           # this floor (lower than the 200 used for per-minute scans,
                           # matching pattern_scanner.py's daily-event-scale floor instead)
                           # still leaves comfortable margin.
WINDOW_HOURS = 3           # 3-hour GMT blocks: 0-3, 3-6, ..., 21-24 -- the user's
                           # 9am-noon suggestion falls exactly on one of these blocks,
                           # no special-casing needed to include it.
YEARS_BACK = 2              # matches the user's own stated hypothesis window
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_eurusd_m1():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from utils.local_settings import find_data_library_root
    root = find_data_library_root()
    if root is None:
        raise FileNotFoundError("Shared DAI-DataLibrary not found.")
    files = sorted((root / "raw" / "majors" / "EURUSD").glob("EURUSD_M1_*.csv"))
    if not files:
        raise FileNotFoundError("No EURUSD M1 file found in the library.")
    path = files[-1]
    print(f"    [i] Loading {path.name} ({path.stat().st_size / 1e6:.0f} MB)...")
    raw = pd.read_csv(
        path, sep="\t",
        names=["date", "time", "open", "high", "low", "close", "tickvol", "vol", "spread"],
        header=0,
    )
    raw["datetime"] = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M:%S")
    raw = raw.set_index("datetime").sort_index()
    return raw[["open", "high", "low", "close"]]


def _weekly_window_returns(df, dow, hour_start, hour_end):
    """One return per WEEK this (weekday, window) occurred -- open of the
    window's first bar to close of the window's last bar, not a per-minute
    forward return. This is the literal "did this specific weekly slot
    move the same way" test, not a per-minute average."""
    mask = (df.index.dayofweek == dow) & (df.index.hour >= hour_start) & (df.index.hour < hour_end)
    sub = df[mask]
    if sub.empty:
        return pd.Series(dtype=float)
    week_key = sub.index.to_period("W")
    opens = sub.groupby(week_key)["open"].first()
    closes = sub.groupby(week_key)["close"].last()
    counts = sub.groupby(week_key).size()
    # A week with a holiday/gap giving only a handful of bars in the window
    # isn't a real occurrence of the pattern -- require most of the window's
    # bars to actually be present (>= 80% of WINDOW_HOURS*60 minutes).
    complete = counts >= (WINDOW_HOURS * 60 * 0.8)
    return ((closes[complete] - opens[complete]) / opens[complete] * 100).dropna()


def _baseline_window_returns(df, hour_start, hour_end, n_target):
    """Unconditional baseline: this same window length's return, sampled at
    every occurrence of that GMT hour block regardless of weekday -- the
    "excess vs. this asset's own baseline over the same horizon" pattern
    used throughout this scanning family, here meaning excess vs. 'this
    window length, any day' rather than vs. the whole dataset's average
    (a like-for-like comparison: same session/liquidity characteristics,
    only the weekday identity differs)."""
    all_returns = []
    for dow in range(7):
        all_returns.append(_weekly_window_returns(df, dow, hour_start, hour_end))
    combined = pd.concat(all_returns) if all_returns else pd.Series(dtype=float)
    return combined.mean(), combined.std(ddof=1), len(combined)


def scan():
    df = load_eurusd_m1()
    cutoff = df.index.max() - pd.DateOffset(years=YEARS_BACK)
    df = df[df.index >= cutoff]
    print(f"    [i] Scanning {df.index.min()} -> {df.index.max()} ({YEARS_BACK}yr window)")

    results = []
    for hour_start in range(0, 24, WINDOW_HOURS):
        hour_end = hour_start + WINDOW_HOURS
        baseline_mean, baseline_std, baseline_n = _baseline_window_returns(df, hour_start, hour_end, None)

        for dow, name in enumerate(WEEKDAY_NAMES):
            moves = _weekly_window_returns(df, dow, hour_start, hour_end)
            n = len(moves)
            if n < MIN_OCCURRENCES:
                continue
            mean = moves.mean()
            std = moves.std(ddof=1)
            if std == 0 or np.isnan(std):
                continue
            excess = mean - baseline_mean
            t_stat = excess / (std / np.sqrt(n))
            win_rate = (np.sign(moves) == np.sign(mean)).mean() if mean != 0 else np.nan
            results.append({
                "weekday": name, "window_gmt": f"{hour_start:02d}:00-{hour_end:02d}:00",
                "n_weeks": n, "mean_pct": round(mean, 4), "baseline_mean_pct": round(baseline_mean, 4),
                "excess_pct": round(excess, 4), "win_rate": round(win_rate, 3), "t_stat": round(t_stat, 2),
            })

    ranked = pd.DataFrame(results).sort_values("t_stat", key=lambda s: s.abs(), ascending=False)

    print(f"\n=== Full grid: {len(ranked)} (weekday, window) candidates cleared the "
          f"{MIN_OCCURRENCES}-occurrence floor, ranked by |t-stat| ===")
    print(ranked.head(15).to_string(index=False))

    user_pick = ranked[(ranked["weekday"] == "Wed") & (ranked["window_gmt"] == "09:00-12:00")]
    print(f"\n=== Your specific guess (Wed 09:00-12:00 GMT) ===")
    if user_pick.empty:
        print("Did not clear the sample floor -- can't be scored.")
    else:
        row = user_pick.iloc[0]
        overall_rank = int((ranked["t_stat"].abs() > abs(row["t_stat"])).sum()) + 1
        print(row.to_string())
        print(f"\nRank {overall_rank} of {len(ranked)} candidates by |t-stat|.")

    out_path = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated" / "weekday_hour_seasonality_scan.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out_path, index=False)
    print(f"\n[OK] Full results -> {out_path}")
    return ranked


if __name__ == "__main__":
    scan()
