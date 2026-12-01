"""
EURUSD variant of pre_news_drift_scan.py, run at the user's request
2026-08-10 ("I was also thinking of how a market reacts prior to a news
event... you could predict the move being up if the market was slowly
decreasing coming up to the news event or something else"). Same two
questions, same statistical discipline, same MIN_SAMPLE floor -- only the
symbol and its relevant currencies (EUR + USD, not GOLD's USD-only) change.
Reuses every function from the original GOLD scan via import rather than
duplicating the logic, so the two scans can never quietly drift apart.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pre_news_drift_scan import (  # noqa: E402
    MIN_SAMPLE, PRE_WINDOWS_MIN, POST_WINDOW_MIN, CALENDAR_PATH,
    build_event_moves, _baseline_drift,
)


def load_eurusd_m1():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from utils.local_settings import find_data_library_root
    root = find_data_library_root()
    files = sorted((root / "raw" / "majors" / "EURUSD").glob("EURUSD_M1_*.csv"))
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


def load_eurusd_relevant_events():
    cal = pd.read_csv(CALENDAR_PATH, parse_dates=["timestamp"])
    return cal[cal["currency"].isin(["EUR", "USD"])].copy()


def main():
    df = load_eurusd_m1()
    events = load_eurusd_relevant_events()
    print(f"    [i] {len(events)} EUR/USD-tagged calendar event(s) overlapping EURUSD's history")

    moves = build_event_moves(df, events)
    print(f"    [i] {len(moves)} event(s) matched against EURUSD price data")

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
    print("\n=== Question 1: directional drift before the release (excess vs. EURUSD's own baseline) ===")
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
    out_dir.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out_dir / "pre_news_drift_scan_eurusd.csv", index=False)
    lean_df.to_csv(out_dir / "pre_news_lean_scan_eurusd.csv", index=False)
    print(f"\n[OK] Written -> {out_dir / 'pre_news_drift_scan_eurusd.csv'} and pre_news_lean_scan_eurusd.csv")


if __name__ == "__main__":
    main()
