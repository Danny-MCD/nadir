"""
Phase 2 of the "regime-aware master scalper" vision: does price show a
real, systematic drift in the run-up to a scheduled high-impact release,
distinct from noise -- the specific claim in the user's original vision
("knows how to profit from how the market reacts to it beforehand")?

Tested on GOLD's full M1 history (2016-2025, already cached locally) vs.
Nadir's calendar (event_history.csv, the same file every news-aware EA in
this repo already reads from). Two separate questions, not one:

  1) DIRECTIONAL DRIFT: is the average pre-event return significantly
     different from GOLD's own unconditional baseline over the same
     window length (same excess-vs-baseline discipline as every other
     scan in this pipeline)? A real, tradeable anticipation effect would
     show up here.
  2) LEAN-INTO-THE-OUTCOME: does the pre-event drift direction correlate
     with the POST-event move direction? If price "leans" the right way
     before the number is even released, that's a genuinely different
     (and much more useful) finding than a directionless pre-event
     volatility bump.

Tested across multiple pre-event windows (15/30/60/120 min) and impact
levels, same 15-sample floor as pattern_scanner.py.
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

MIN_SAMPLE = 15
PRE_WINDOWS_MIN = (15, 30, 60, 120)
POST_WINDOW_MIN = 30  # fixed post-event window for the lean-into-outcome check

CALENDAR_PATH = Path(__file__).resolve().parents[4] / "data" / "calendar" / "event_history.csv"


def load_gold_relevant_events():
    cal = pd.read_csv(CALENDAR_PATH, parse_dates=["timestamp"])
    # GOLD's currency exposure per SymbolExposedTo's convention used
    # throughout the EAs: base/quote split doesn't apply to GOLD (see
    # InpNonFxCurrencyMap in NewsStraddleManager) -- it's mapped to USD.
    return cal[cal["currency"] == "USD"].copy()


def _price_at_or_before(price_series, ts):
    idx = price_series.index.searchsorted(ts, side="right") - 1
    if idx < 0:
        return None
    return price_series.iloc[idx]


def _price_at_or_after(price_series, ts):
    idx = price_series.index.searchsorted(ts, side="left")
    if idx >= len(price_series):
        return None
    return price_series.iloc[idx]


def build_event_moves(df, events):
    closes = df["close"]
    rows = []
    for _, ev in events.iterrows():
        t = ev["timestamp"]
        row = {"timestamp": t, "impact": ev["impact"], "event": ev["event"]}
        base_price = _price_at_or_before(closes, t)
        if base_price is None:
            continue
        for w in PRE_WINDOWS_MIN:
            pre_price = _price_at_or_before(closes, t - pd.Timedelta(minutes=w))
            row[f"pre_{w}m_pct"] = (base_price - pre_price) / pre_price * 100 if pre_price else None
        post_price = _price_at_or_after(closes, t + pd.Timedelta(minutes=POST_WINDOW_MIN))
        row["post_30m_pct"] = (post_price - base_price) / base_price * 100 if post_price else None
        rows.append(row)
    return pd.DataFrame(rows)


def _baseline_drift(df, window_min):
    closes = df["close"]
    pct = (closes - closes.shift(window_min)) / closes.shift(window_min) * 100
    return pct.mean(), pct.std()


def main():
    df = load_m1()
    events = load_gold_relevant_events()
    print(f"    [i] {len(events)} USD-tagged calendar event(s) overlapping GOLD's history")

    moves = build_event_moves(df, events)
    print(f"    [i] {len(moves)} event(s) matched against GOLD price data")

    results = []
    for impact in ("high", "medium", "low"):
        for w in PRE_WINDOWS_MIN:
            col = f"pre_{w}m_pct"
            sub = moves[moves["impact"].str.lower() == impact][col].dropna()
            n = len(sub)
            if n < MIN_SAMPLE:
                continue
            mean = sub.mean()
            std = sub.std(ddof=1)
            if std == 0 or np.isnan(std):
                continue
            base_mean, base_std = _baseline_drift(df, w)
            excess = mean - base_mean
            t_stat = excess / (std / np.sqrt(n))
            results.append({
                "impact": impact, "pre_window_min": w, "n": n,
                "mean_pct": round(mean, 4), "baseline_mean_pct": round(base_mean, 4),
                "excess_mean_pct": round(excess, 4), "excess_t_stat": round(t_stat, 2),
            })

    ranked = pd.DataFrame(results).sort_values("excess_t_stat", key=lambda s: s.abs(), ascending=False)
    print("\n=== Question 1: directional drift before the release (excess vs. GOLD's own baseline) ===")
    print(ranked.to_string(index=False) if not ranked.empty else "No candidate cleared the sample floor.")

    print("\n=== Question 2: does the pre-event drift LEAN toward the actual post-event move? ===")
    lean_results = []
    for impact in ("high", "medium", "low"):
        for w in PRE_WINDOWS_MIN:
            sub = moves[moves["impact"].str.lower() == impact][[f"pre_{w}m_pct", "post_30m_pct"]].dropna()
            n = len(sub)
            if n < MIN_SAMPLE:
                continue
            same_sign = (np.sign(sub[f"pre_{w}m_pct"]) == np.sign(sub["post_30m_pct"])).mean()
            corr = sub[f"pre_{w}m_pct"].corr(sub["post_30m_pct"])
            lean_results.append({"impact": impact, "pre_window_min": w, "n": n,
                                  "same_direction_rate": round(same_sign, 3), "correlation": round(corr, 3)})
    lean_df = pd.DataFrame(lean_results)
    print(lean_df.to_string(index=False) if not lean_df.empty else "No candidate cleared the sample floor.")
    print("\n(same_direction_rate near 50% / correlation near 0 = no lean, pure noise -- "
          "meaningfully above 50%/positive correlation would be the real finding to chase)")

    out_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"
    ranked.to_csv(out_dir / "pre_news_drift_scan.csv", index=False)
    lean_df.to_csv(out_dir / "pre_news_lean_scan.csv", index=False)
    print(f"\n[✔] Written -> {out_dir / 'pre_news_drift_scan.csv'} and pre_news_lean_scan.csv")


if __name__ == "__main__":
    main()
