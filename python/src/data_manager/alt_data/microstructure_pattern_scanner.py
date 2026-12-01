"""
Screens two of the "unorthodox scalping" ideas that are actually testable
with data this project has (M1 OHLC, no real order book, no trade-side
tape) -- temporal/calendar micro-anomalies and volatility compression-
expansion flips -- against GOLD's M1 history using the same screening
discipline as pattern_scanner.py: excess vs. the asset's own unconditional
baseline over the same horizon, a hard minimum-sample floor, ranked by
t-stat, not raw magnitude.

Deliberately NOT attempted here (see the chat discussion this was built
from): "liquidity vacuum" order-book refill dynamics (no real order book
exists for retail FX/CFD -- dealing-desk market makers, not an exchange)
and sentiment/narrative velocity at 1-15 minute granularity (no free data
source updates that fast -- GDELT is 15min/daily batch, Twitter/X API is
no longer meaningfully free). Building a "proxy" for either and presenting
it as the real thing would be worse than just saying so.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

MIN_SAMPLE = 200          # much higher floor than the daily-event scanner --
                           # M1 data has huge sample sizes, so a "significant"
                           # result on a thin sample here is even less trustworthy
HORIZONS_MIN = (5, 15, 30)
LIBRARY_GOLD_GLOB = "GOLD_M1_*.csv"


def _find_gold_m1():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from utils.local_settings import find_data_library_root
    root = find_data_library_root()
    if root is None:
        raise FileNotFoundError("Shared DAI-DataLibrary not found.")
    files = sorted((root / "raw" / "metals" / "GOLD").glob(LIBRARY_GOLD_GLOB))
    if not files:
        raise FileNotFoundError("No GOLD M1 file found in the library.")
    return files[-1]


def load_m1():
    path = _find_gold_m1()
    print(f"    [i] Loading {path.name} ({path.stat().st_size / 1e6:.0f} MB)...")
    raw = pd.read_csv(
        path, sep="\t",
        names=["date", "time", "open", "high", "low", "close", "tickvol", "vol", "spread"],
        header=0,
    )
    raw["datetime"] = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M:%S")
    raw = raw.set_index("datetime").sort_index()
    return raw


def _add_forward_returns(df):
    for h in HORIZONS_MIN:
        df[f"fwd_{h}m_pct"] = (df["close"].shift(-h) - df["close"]) / df["close"] * 100
    return df


def _score(sample_moves, baseline_mean, baseline_n):
    moves = sample_moves.dropna()
    n = len(moves)
    if n < MIN_SAMPLE:
        return None
    mean = moves.mean()
    std = moves.std(ddof=1)
    if std == 0 or np.isnan(std):
        return None
    excess = mean - baseline_mean
    excess_t = excess / (std / np.sqrt(n))
    win_rate = (np.sign(moves) == np.sign(mean)).mean() if mean != 0 else np.nan
    return {"n": n, "mean_pct": round(mean, 4), "baseline_mean_pct": round(baseline_mean, 4),
            "excess_mean_pct": round(excess, 4), "win_rate": round(win_rate, 3), "excess_t_stat": round(excess_t, 2)}


def scan_temporal(df):
    """Idea #4: minute-of-hour / hour-of-day / day-of-week as a primary
    feature -- does forward return differ meaningfully by time bucket,
    beyond the asset's overall drift."""
    results = []
    for h in HORIZONS_MIN:
        col = f"fwd_{h}m_pct"
        baseline_mean = df[col].mean()

        for hour in range(24):
            sub = df[df.index.hour == hour][col]
            r = _score(sub, baseline_mean, len(df))
            if r:
                results.append({"pattern": f"Hour-of-day (UTC) == {hour}", "horizon_min": h, **r})

        for dow, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
            sub = df[df.index.dayofweek == dow][col]
            r = _score(sub, baseline_mean, len(df))
            if r:
                results.append({"pattern": f"Day-of-week == {name}", "horizon_min": h, **r})

        # First/last 30 min of the 3 major session opens (UTC-approximate:
        # Tokyo ~00:00, London ~08:00, New York ~13:00)
        for label, start_hour in (("Tokyo open", 0), ("London open", 8), ("New York open", 13)):
            mask = (df.index.hour == start_hour) & (df.index.minute < 30)
            r = _score(df[mask][col], baseline_mean, len(df))
            if r:
                results.append({"pattern": f"First 30min of {label}", "horizon_min": h, **r})

    return results


def scan_vol_compression(df):
    """Idea #6: after extreme short-term range compression, does the
    first expansion move continue or revert over the next few bars."""
    ret = df["close"].pct_change()
    df = df.copy()
    df["realized_vol_10"] = ret.rolling(10).std()
    df["realized_vol_60"] = ret.rolling(60).std()
    df["compression_ratio"] = df["realized_vol_10"] / df["realized_vol_60"]
    df["compression_pctile"] = df["compression_ratio"].rolling(500).rank(pct=True)

    df["bar_range"] = df["high"] - df["low"]
    df["range_z"] = (df["bar_range"] - df["bar_range"].rolling(60).mean()) / df["bar_range"].rolling(60).std()
    df["bar_return"] = df["close"] - df["open"]

    results = []
    for h in HORIZONS_MIN:
        col = f"fwd_{h}m_pct"
        baseline_mean = df[col].mean()

        for compress_thresh in (0.10, 0.20):
            # Compressed regime (bottom decile/quintile of recent vol-ratio), THEN a big expansion bar
            compressed = df["compression_pctile"] <= compress_thresh
            for expand_z in (1.5, 2.0):
                expansion_bar = df["range_z"] >= expand_z
                is_up = df["bar_return"] > 0

                setup_up = df[compressed.shift(1).fillna(False) & expansion_bar & is_up]
                r = _score(setup_up[col], baseline_mean, len(df))
                if r:
                    results.append({"pattern": f"Compression(<=p{int(compress_thresh*100)}) then UP expansion bar(z>={expand_z}) -- CONTINUATION test",
                                     "horizon_min": h, **r})

                setup_down = df[compressed.shift(1).fillna(False) & expansion_bar & ~is_up]
                r = _score(setup_down[col], baseline_mean, len(df))
                if r:
                    results.append({"pattern": f"Compression(<=p{int(compress_thresh*100)}) then DOWN expansion bar(z>={expand_z}) -- CONTINUATION test",
                                     "horizon_min": h, **r})

    return results


def main():
    raw = load_m1()
    raw = _add_forward_returns(raw)

    temporal = scan_temporal(raw)
    vol = scan_vol_compression(raw)
    all_results = temporal + vol

    ranked = pd.DataFrame(all_results)
    ranked["abs_t"] = ranked["excess_t_stat"].abs()
    ranked = ranked.sort_values("abs_t", ascending=False).drop(columns=["abs_t"])

    out_path = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated" / "microstructure_scan_ranked.csv"
    ranked.to_csv(out_path, index=False)
    print(f"[✔] {len(ranked)} candidate(s) scanned on GOLD M1 (min sample {MIN_SAMPLE}) -> {out_path}")
    print()
    cols = ["pattern", "horizon_min", "n", "mean_pct", "baseline_mean_pct", "excess_mean_pct", "win_rate", "excess_t_stat"]
    print(ranked[cols].head(30).to_string(index=False))
    return ranked


if __name__ == "__main__":
    main()
