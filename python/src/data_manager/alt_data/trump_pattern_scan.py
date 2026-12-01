"""
Screens the Trump-coverage signal (trump_statements_fetcher.py) against
CrudeOIL, testing the specific hypothesis raised live: that a spike in
Trump-related news coverage/tone moves CrudeOIL even absent a real
on-the-ground event -- a genuinely different mechanism from
geopolitical_fetcher.py's actual-conflict-event signal (this is a
"talk volume/tone" signal, not a "verified event occurred" signal).

Same discipline as pattern_scanner.py: excess vs. CrudeOIL's own
unconditional baseline move, 15-sample floor, ranked by |excess t-stat|.
Tests BOTH volume spikes (lots of Trump coverage) and tone extremes (very
negative coverage), on both the general and oil-specific mention counts.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commodity_prices import load_all as load_all_commodity_prices
from utils.local_settings import find_data_library_root

MIN_SAMPLE = 15
WINDOWS = (1, 3, 5)


def load_trump_data():
    root = find_data_library_root()
    path = root / "raw" / "geopolitical" / "trump_statements_daily.csv"
    return pd.read_csv(path, parse_dates=["timestamp"])


def _attach_price_moves(df, price_df):
    dates = price_df.index.to_numpy()
    closes = price_df["close"].to_numpy()
    out = df.copy()
    for w in WINDOWS:
        moves = []
        for ev_date in out["timestamp"]:
            pos = dates.searchsorted(pd.Timestamp(ev_date).to_datetime64(), side="right") - 1
            if pos < 0 or pos + w >= len(closes):
                moves.append(None)
                continue
            base = closes[pos]
            moves.append(round((closes[pos + w] - base) / base * 100, 3) if base else None)
        out[f"move_{w}d_pct"] = moves
    return out


def _score(moves, baseline_mean):
    moves = moves.dropna()
    n = len(moves)
    if n < MIN_SAMPLE:
        return None
    mean = moves.mean()
    std = moves.std(ddof=1)
    if std == 0 or np.isnan(std):
        return None
    excess = mean - baseline_mean
    t = excess / (std / np.sqrt(n))
    win_rate = (np.sign(moves) == np.sign(mean)).mean() if mean != 0 else np.nan
    return {"n": n, "mean_pct": round(mean, 3), "baseline_mean_pct": round(baseline_mean, 3),
            "excess_mean_pct": round(excess, 3), "win_rate": round(win_rate, 3), "excess_t_stat": round(t, 2)}


def main():
    trump = load_trump_data()
    prices = load_all_commodity_prices()
    crude = prices["CRUDEOIL"]

    joined = _attach_price_moves(trump, crude)

    baseline = {}
    for w in WINDOWS:
        closes = crude["close"]
        pct = (closes.shift(-w) - closes) / closes * 100
        baseline[w] = pct.mean()

    candidates = [
        ("Trump mentions >= p85", lambda df: df[df["trump_mentions"] >= df["trump_mentions"].quantile(0.85)]),
        ("Trump mentions >= p90", lambda df: df[df["trump_mentions"] >= df["trump_mentions"].quantile(0.90)]),
        ("Trump OIL-context mentions >= p85", lambda df: df[df["trump_oil_mentions"] >= df["trump_oil_mentions"].quantile(0.85)]),
        ("Trump OIL-context mentions >= p90", lambda df: df[df["trump_oil_mentions"] >= df["trump_oil_mentions"].quantile(0.90)]),
        ("Trump avg tone <= p10 (most negative)", lambda df: df[df["trump_avg_tone"] <= df["trump_avg_tone"].quantile(0.10)]),
        ("Trump OIL-context tone <= p10 (most negative)", lambda df: df[df["trump_oil_avg_tone"] <= df["trump_oil_avg_tone"].quantile(0.10)]),
        ("Trump mentions >= p85 AND tone <= p25", lambda df: df[(df["trump_mentions"] >= df["trump_mentions"].quantile(0.85)) & (df["trump_avg_tone"] <= df["trump_avg_tone"].quantile(0.25))]),
        ("Day-over-day Trump mentions SURGE (>=2x prior day)", lambda df: df[df["trump_mentions"] >= 2 * df["trump_mentions"].shift(1)]),
    ]

    results = []
    for label, filt in candidates:
        sub = filt(joined)
        for w in WINDOWS:
            r = _score(sub[f"move_{w}d_pct"], baseline[w])
            if r:
                results.append({"pattern": label, "window_days": w, **r})

    ranked = pd.DataFrame(results)
    if ranked.empty:
        print("No candidate cleared the minimum sample size.")
        return ranked
    ranked["abs_t"] = ranked["excess_t_stat"].abs()
    ranked = ranked.sort_values("abs_t", ascending=False).drop(columns=["abs_t"])

    out_path = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated" / "trump_pattern_scan_ranked.csv"
    ranked.to_csv(out_path, index=False)
    print(f"[✔] {len(ranked)} candidate(s) scanned (n={len(joined)} days total) -> {out_path}")
    print()
    print(ranked.to_string(index=False))
    return ranked


if __name__ == "__main__":
    main()
