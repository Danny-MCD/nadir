"""
Turns the pattern_scanner.py survivors into an actual trade simulation --
not just "the average move after this event was positive" (which the
scanner already answers) but "if you actually traded this, one position
at a time, paying a realistic spread, what would your account have done."

Deliberately conservative on things the scanner glosses over:
  - NO OVERLAPPING POSITIONS. A pattern that fires often (e.g. M>=6.0
    earthquakes, roughly weekly) would let the scanner's per-event stats
    count heavily-overlapping windows as independent samples -- a real
    account can't do that with one position size. A new signal is
    skipped entirely while a prior trade from the SAME pattern is still
    open, so the trade count here is materially lower than the
    scanner's "n" and that's intentional, not a bug.
  - A flat round-trip cost assumption (spread + slippage), since this
    works off daily closes rather than tick data -- clearly stated, not
    hidden in the numbers.
  - Fixed FRACTIONAL position sizing (not full equity per trade), since
    none of these patterns carry a stop-loss -- full-equity sizing on an
    unstopped directional bet is not a responsible way to size this.
  - A buy-and-hold benchmark over the same exact period, so "the pattern
    made money" can be judged against "the asset went up anyway."
"""
import sys
from pathlib import Path

import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commodity_prices import load_all as load_all_commodity_prices

DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"

STARTING_EQUITY = 10_000.0
POSITION_FRACTION = 0.25  # of current equity risked per trade -- conservative,
                           # given none of these patterns carry a stop-loss
ROUND_TRIP_COST_PCT = {
    "GOLD": 0.05, "CRUDEOIL": 0.08,
    # European energy candidates -- each is the LIVE-MEASURED bid/ask spread (checked against this
    # broker, same discipline as GOLD's own measured $0.34 spread elsewhere in this project), padded
    # up for slippage by roughly the same proportion GOLD's own 0.05% carries over its ~0.011% raw
    # spread -- NOT the raw number itself, a deliberate conservative buffer, stated plainly rather
    # than left looking like an exact measurement.
    "ENEL_IT": 0.15,    # measured 0.09%
    "RWE_DE": 0.25,     # measured 0.17%
    "ENGIE_FR": 0.20,   # measured 0.14%
    "ENI_IT": 0.15,     # measured 0.09%
    "BP_UK": 0.20,      # measured 0.13%
    "EUROPE_50": 0.08,  # measured 0.03%
    "FRANCE_40": 0.08,  # measured 0.03%
    # Geopolitical-shape extension candidates (2026-08-17) -- live-measured the same way.
    "USDCHF": 0.03,         # measured 0.0161%
    "USDJPY": 0.02,         # measured 0.0082%
    "EURUSD": 0.02,         # measured 0.0069%
    "BAE_SYSTEMS": 0.30,    # measured 0.2094%
    "RHEINMETALL_DE": 0.10, # measured 0.0602%
    "EXPEDITORS": 0.55,     # measured 0.4159% -- the widest of any candidate in this project so far
}


def _read_with_mixed_timestamps(path):
    # disasters_vs_price.csv mixes earthquake (millisecond) and hurricane
    # (whole-second) timestamp precision -- same root cause as the
    # disaster_fetcher.py fix, format="mixed" handles both in one column.
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")
    return df


def _load_event_sources():
    return {
        "disasters": _read_with_mixed_timestamps(DATA_DIR / "disasters_vs_price.csv"),
        "weather": pd.read_csv(DATA_DIR / "weather_vs_price.csv", parse_dates=["timestamp"]),
        "geopolitical_daily": pd.read_csv(DATA_DIR / "geopolitical_daily_vs_price.csv", parse_dates=["timestamp"]),
        "europe_weather": pd.read_csv(DATA_DIR / "europe_weather_vs_price.csv", parse_dates=["timestamp"]),
        "europe_weather_sustained": pd.read_csv(DATA_DIR / "europe_weather_sustained_vs_price.csv", parse_dates=["timestamp"]),
        "europe_weather_forecast_surprise": pd.read_csv(DATA_DIR / "europe_weather_forecast_surprise_vs_price.csv", parse_dates=["timestamp"]),
        "central_bank_rate": pd.read_csv(DATA_DIR / "central_bank_rate_vs_price.csv", parse_dates=["timestamp"]),
    }


def _trigger_dates(events, source_name, filter_fn):
    df = events[source_name]
    sub = filter_fn(df)
    return sorted(pd.to_datetime(sub["timestamp"], format="mixed").dt.normalize().unique())


def simulate(trigger_dates, price_df, commodity, direction, hold_days, label):
    """direction: +1 for long, -1 for short. Walks trigger dates in order,
    skips any date that falls before the prior trade (from THIS pattern)
    has exited -- one position at a time, no stacking."""
    dates = price_df.index.to_numpy()
    closes = price_df["close"].to_numpy()
    cost_pct = ROUND_TRIP_COST_PCT[commodity]

    equity = STARTING_EQUITY
    equity_curve = [(None, equity)]
    trades = []
    blocked_until = pd.Timestamp.min

    for trig in trigger_dates:
        if trig < blocked_until:
            continue  # a prior trade from this same pattern is still open
        pos = dates.searchsorted(pd.Timestamp(trig).to_datetime64(), side="right") - 1
        if pos < 0 or pos + hold_days >= len(closes):
            continue
        entry_price = closes[pos]
        exit_price = closes[pos + hold_days]
        entry_date, exit_date = dates[pos], dates[pos + hold_days]

        raw_pct = (exit_price - entry_price) / entry_price * 100 * direction
        net_pct = raw_pct - cost_pct

        stake = equity * POSITION_FRACTION
        pnl = stake * (net_pct / 100)
        equity += pnl

        trades.append({
            "pattern": label, "entry_date": pd.Timestamp(entry_date), "exit_date": pd.Timestamp(exit_date),
            "entry_price": entry_price, "exit_price": exit_price,
            "raw_pct": round(raw_pct, 3), "net_pct": round(net_pct, 3),
            "pnl": round(pnl, 2), "equity_after": round(equity, 2),
        })
        equity_curve.append((pd.Timestamp(exit_date), equity))
        blocked_until = pd.Timestamp(exit_date)

    return pd.DataFrame(trades), equity_curve


def _max_drawdown_pct(equity_curve):
    peak = STARTING_EQUITY
    max_dd = 0.0
    for _, eq in equity_curve:
        peak = max(peak, eq)
        dd = (peak - eq) / peak * 100
        max_dd = max(max_dd, dd)
    return round(max_dd, 2)


def _risk_adjusted_ratio(return_pct, max_dd_pct):
    """Return / max-drawdown -- a simple Calmar-style risk-adjusted measure,
    added 2026-08-17 specifically to answer whether "beats buy-and-hold"
    (a bar this project has flagged more than once as potentially unfair
    to a low-frequency event strategy competing against a multi-year bull
    run) was hiding a pattern that's actually better PER UNIT OF PAIN, even
    where it loses on raw return. Not a true Sharpe (needs a return series'
    volatility, which a handful of discrete trades doesn't estimate well)
    -- max drawdown is a more honest risk measure at this trade count."""
    if max_dd_pct is None or max_dd_pct <= 0:
        return None
    return round(return_pct / max_dd_pct, 3)


def _buy_and_hold_pct(price_df, start_date, end_date):
    dates = price_df.index.to_numpy()
    closes = price_df["close"].to_numpy()
    s = dates.searchsorted(pd.Timestamp(start_date).to_datetime64(), side="left")
    e = dates.searchsorted(pd.Timestamp(end_date).to_datetime64(), side="right") - 1
    if s >= len(closes) or e >= len(closes) or e <= s:
        return None, None
    window = closes[s:e + 1]
    ret_pct = round((window[-1] - window[0]) / window[0] * 100, 2)
    running_peak = pd.Series(window).cummax()
    dd_pct = round(((running_peak - window) / running_peak * 100).max(), 2)
    return ret_pct, dd_pct


PATTERNS = [
    dict(
        label="Unusually hot (>=8C) Gulf/Permian weather -> LONG CrudeOIL, 5d hold",
        source="weather", commodity="CRUDEOIL", direction=1, hold_days=5,
        filter_fn=lambda df: df[(df["direction"] == "unusually_hot") & (df["temp_anomaly_c"] >= 8.0)],
    ),
    dict(
        label="Severe+high-volume conflict day (Goldstein<=-10 & count>=median) -> LONG GOLD, 5d hold",
        source="geopolitical_daily", commodity="GOLD", direction=1, hold_days=5,
        filter_fn=lambda df: df[(df["goldstein_min"] <= -10.0) & (df["conflict_event_count"] >= df["conflict_event_count"].median())],
    ),
    dict(
        label="High-volume conflict day (event count >= p85) -> LONG CrudeOIL, 5d hold",
        source="geopolitical_daily", commodity="CRUDEOIL", direction=1, hold_days=5,
        filter_fn=lambda df: df[df["conflict_event_count"] >= df["conflict_event_count"].quantile(0.85)],
    ),
    dict(
        label="Major earthquake (M>=6.0) -> LONG GOLD, 1d hold",
        source="disasters", commodity="GOLD", direction=1, hold_days=1,
        filter_fn=lambda df: df[(df["source"] == "usgs_earthquake") & (df["magnitude"] >= 6.0)],
    ),
    dict(
        label="Hurricane forms (peak category>=1) -> SHORT CrudeOIL, 1d hold",
        source="disasters", commodity="CRUDEOIL", direction=-1, hold_days=1,
        filter_fn=lambda df: df[(df["source"] == "noaa_hurricane") & (df["category"] >= 1)],
    ),
    # --- European weather -> energy, Phase 1 (see the plan doc). Only the pattern_scanner.py
    # survivors with a REAL sample size (n=184-554) are backtested here -- several scanner
    # candidates with n=19 and excess t-stats of 12-16 were deliberately EXCLUDED: that
    # combination (tiny sample, huge t-stat) is a classic small-sample artifact (1-2 outlier
    # events dominating the mean), not evidence of a real pattern, so they don't get the
    # credibility of being backtested as if they were.
    dict(
        label="Wind z>=2.0 (any region) -> LONG ENEL_IT, 5d hold",
        source="europe_weather", commodity="ENEL_IT", direction=1, hold_days=5,
        filter_fn=lambda df: df[df["wind_zscore"] >= 2.0],
    ),
    dict(
        label="Temp high z>=2.0 (any region) -> LONG BP_UK, 5d hold",
        source="europe_weather", commodity="BP_UK", direction=1, hold_days=5,
        filter_fn=lambda df: df[df["temp_zscore"] >= 2.0],
    ),
    dict(
        label="Temp high z>=2.0 (any region) -> LONG ENI_IT, 1d hold",
        source="europe_weather", commodity="ENI_IT", direction=1, hold_days=1,
        filter_fn=lambda df: df[df["temp_zscore"] >= 2.0],
    ),
    dict(
        label="Temp low z>=2.0 (any region) -> LONG ENEL_IT, 1d hold",
        source="europe_weather", commodity="ENEL_IT", direction=1, hold_days=1,
        filter_fn=lambda df: df[df["temp_zscore"] <= -2.0],
    ),
    # --- Sustained/cumulative follow-up, per the user's "mounting pressure over days, not a
    # single day" hypothesis. Direction is set to match what the DATA showed in the scanner
    # (all positive excess mean), not forced to match a theorized mechanism.
    dict(
        label="Sustained hot spell (any region) -> LONG ENEL_IT, 5d hold",
        source="europe_weather_sustained", commodity="ENEL_IT", direction=1, hold_days=5,
        filter_fn=lambda df: df[df["direction"] == "sustained_hot"],
    ),
    dict(
        label="Sustained windy spell (any region) -> LONG ENEL_IT, 5d hold",
        source="europe_weather_sustained", commodity="ENEL_IT", direction=1, hold_days=5,
        filter_fn=lambda df: df[df["direction"] == "sustained_windy"],
    ),
    dict(
        label="SUSTAINED COMPOUND cold+calm (any region) -> LONG EUROPE_50, 5d hold",
        source="europe_weather_sustained", commodity="EUROPE_50", direction=1, hold_days=5,
        filter_fn=lambda df: df[df["is_sustained_cold_and_calm"] == True],  # noqa: E712
    ),
    dict(
        label="SUSTAINED COMPOUND cold+calm (any region) -> LONG FRANCE_40, 5d hold",
        source="europe_weather_sustained", commodity="FRANCE_40", direction=1, hold_days=5,
        filter_fn=lambda df: df[df["is_sustained_cold_and_calm"] == True],  # noqa: E712
    ),
    # --- Forecast-surprise follow-up: the genuinely actionable version (reacts to a forecast
    # REVISION, timestamped to when it was knowable -- see europe_weather_forecast_surprise_
    # fetcher.py). Direction matches the empirical sign from the scanner, not a forced theory.
    dict(
        label="Wind forecast turned lower z>=2.0 (any region) -> LONG BP_UK, 3d hold",
        source="europe_weather_forecast_surprise", commodity="BP_UK", direction=1, hold_days=3,
        filter_fn=lambda df: df[df["wind_revision_zscore"] <= -2.0],
    ),
    dict(
        label="FORECAST-SURPRISE COMPOUND colder+calmer (any region) -> LONG GOLD, 3d hold",
        source="europe_weather_forecast_surprise", commodity="GOLD", direction=1, hold_days=3,
        filter_fn=lambda df: df[df["is_surprise_colder_and_calmer"] == True],  # noqa: E712
    ),
    dict(
        label="FORECAST-SURPRISE COMPOUND colder+calmer (any region) -> LONG ENEL_IT, 1d hold",
        source="europe_weather_forecast_surprise", commodity="ENEL_IT", direction=1, hold_days=1,
        filter_fn=lambda df: df[df["is_surprise_colder_and_calmer"] == True],  # noqa: E712
    ),
    dict(
        label="FORECAST-SURPRISE COMPOUND colder+calmer (any region) -> LONG EUROPE_50, 1d hold",
        source="europe_weather_forecast_surprise", commodity="EUROPE_50", direction=1, hold_days=1,
        filter_fn=lambda df: df[df["is_surprise_colder_and_calmer"] == True],  # noqa: E712
    ),
    # --- Small-sample follow-up on the sustained/cumulative candidate that showed the highest
    # win rate of the whole batch: LONDON-SPECIFIC (not "any region"), stricter spell>=3d floor.
    # n=15 is right at MIN_SAMPLE -- included because it's a natural stricter version of an
    # already-promising pattern, not a fishing expedition, but treated as a small-sample
    # curiosity, not a new finding, until it has more data behind it.
    dict(
        label="SUSTAINED COMPOUND cold+calm, spell>=3d, London_UK only -> LONG EUROPE_50, 3d hold (SMALL SAMPLE)",
        source="europe_weather_sustained", commodity="EUROPE_50", direction=1, hold_days=3,
        filter_fn=lambda df: df[(df["is_sustained_cold_and_calm"] == True) & (df["spell_length_days"] >= 3) & (df["region"] == "London_UK")],  # noqa: E712
    ),
    # --- Geopolitical-shape extension (2026-08-17): does the ONE proven pattern (conflict volume
    # -> CrudeOIL) generalize to instruments with a more DIRECT economic link to conflict than
    # gold/oil? See pattern_scanner.py's scan_geopolitical_extended(). USDCHF was scanned and
    # EXCLUDED -- nothing cleared excess_t > ~1.9, a clean null for the "CHF safe-haven" leg.
    dict(
        label="Severe conflict day (Goldstein<=-10) -> LONG EXPEDITORS, 5d hold",
        source="geopolitical_daily", commodity="EXPEDITORS", direction=1, hold_days=5,
        filter_fn=lambda df: df[df["goldstein_min"] <= -10.0],
    ),
    dict(
        label="High-volume conflict day (event count >= p75) -> LONG BAE_SYSTEMS, 3d hold",
        source="geopolitical_daily", commodity="BAE_SYSTEMS", direction=1, hold_days=3,
        filter_fn=lambda df: df[df["conflict_event_count"] >= df["conflict_event_count"].quantile(0.75)],
    ),
    dict(
        label="High-volume conflict day (event count >= p75) -> LONG RHEINMETALL_DE, 1d hold",
        source="geopolitical_daily", commodity="RHEINMETALL_DE", direction=1, hold_days=1,
        filter_fn=lambda df: df[df["conflict_event_count"] >= df["conflict_event_count"].quantile(0.75)],
    ),
    dict(
        # Direction matches the DATA (USDJPY rose -- dollar strengthened more than yen -- on
        # these conflict spikes), not the textbook "yen is the safe haven" assumption. Worth
        # noting plainly: this contradicts the simple safe-haven story rather than confirming it.
        label="High-volume conflict day (event count >= p90) -> LONG USDJPY, 5d hold",
        source="geopolitical_daily", commodity="USDJPY", direction=1, hold_days=5,
        filter_fn=lambda df: df[df["conflict_event_count"] >= df["conflict_event_count"].quantile(0.90)],
    ),
    # --- Central bank rate-decision catalyst (2026-08-17): see central_bank_rate_fetcher.py for
    # why this is a magnitude-of-change scan, not the originally-intended forecast-surprise
    # version. Both candidates below are small-sample (n=16-33) -- included to show the actual
    # trade-level result rather than stopping at the screen, same discipline as everywhere else
    # in this project, but flagged plainly as weak/small-sample from the start.
    dict(
        label="ECB/Fed rate CUT >=0.25pt (any currency) -> LONG GOLD, 1d hold (SMALL SAMPLE)",
        source="central_bank_rate", commodity="GOLD", direction=1, hold_days=1,
        filter_fn=lambda df: df[(df["direction"] == "cut") & (df["rate_change_pct"].abs() >= 0.25)],
    ),
    dict(
        label="ECB/Fed rate HIKE >=0.25pt (any currency) -> LONG USDCHF, 1d hold (SMALL SAMPLE)",
        source="central_bank_rate", commodity="USDCHF", direction=1, hold_days=1,
        filter_fn=lambda df: df[(df["direction"] == "hike") & (df["rate_change_pct"].abs() >= 0.25)],
    ),
]


def _half_split_check(trades_df):
    """Poor-man's out-of-sample check: chronological first half vs second
    half of the SAME trade sequence. A real edge should show up in both
    halves, not just one -- a pattern that's only positive in one half is
    much more likely to be one cluster of events (a single storm season, a
    single war) driving the whole result than a repeatable effect."""
    if len(trades_df) < 10:
        return {"first_half_avg_net_pct": None, "first_half_win_rate": None,
                "second_half_avg_net_pct": None, "second_half_win_rate": None,
                "consistent_sign": None}
    mid = len(trades_df) // 2
    first, second = trades_df.iloc[:mid], trades_df.iloc[mid:]
    f_mean, s_mean = first["net_pct"].mean(), second["net_pct"].mean()
    return {
        "first_half_avg_net_pct": round(f_mean, 3),
        "first_half_win_rate": round((first["net_pct"] > 0).mean(), 3),
        "second_half_avg_net_pct": round(s_mean, 3),
        "second_half_win_rate": round((second["net_pct"] > 0).mean(), 3),
        "consistent_sign": bool((f_mean > 0) == (s_mean > 0)),
    }


def main():
    events = _load_event_sources()
    prices = load_all_commodity_prices()

    summary_rows = []
    all_trades = []
    for spec in PATTERNS:
        trig_dates = _trigger_dates(events, spec["source"], spec["filter_fn"])
        price_df = prices[spec["commodity"]]
        trades_df, equity_curve = simulate(trig_dates, price_df, spec["commodity"], spec["direction"], spec["hold_days"], spec["label"])

        if trades_df.empty:
            summary_rows.append({"pattern": spec["label"], "signals_found": len(trig_dates), "trades_taken": 0})
            continue

        final_equity = equity_curve[-1][1]
        total_return_pct = round((final_equity - STARTING_EQUITY) / STARTING_EQUITY * 100, 2)
        win_rate = round((trades_df["net_pct"] > 0).mean(), 3)
        avg_net_pct = round(trades_df["net_pct"].mean(), 3)
        max_dd = _max_drawdown_pct(equity_curve)
        bh_pct, bh_dd_pct = _buy_and_hold_pct(price_df, trades_df["entry_date"].min(), trades_df["exit_date"].max())

        strategy_risk_adj = _risk_adjusted_ratio(total_return_pct, max_dd)
        bh_risk_adj = _risk_adjusted_ratio(bh_pct, bh_dd_pct) if bh_pct is not None else None

        summary_rows.append({
            "pattern": spec["label"],
            "signals_found": len(trig_dates),
            "trades_taken": len(trades_df),
            "period": f"{trades_df['entry_date'].min().date()} -> {trades_df['exit_date'].max().date()}",
            "win_rate": win_rate,
            "avg_net_pct_per_trade": avg_net_pct,
            "strategy_return_pct": total_return_pct,
            "strategy_max_dd_pct": max_dd,
            "strategy_return_per_dd": strategy_risk_adj,
            "buy_and_hold_return_pct": bh_pct,
            "buy_and_hold_max_dd_pct": bh_dd_pct,
            "buy_and_hold_return_per_dd": bh_risk_adj,
            "beats_buy_and_hold": (total_return_pct > bh_pct) if bh_pct is not None else None,
            "beats_buy_and_hold_risk_adjusted": (strategy_risk_adj > bh_risk_adj) if (strategy_risk_adj is not None and bh_risk_adj is not None) else None,
            **_half_split_check(trades_df),
        })
        all_trades.append(trades_df)

    summary = pd.DataFrame(summary_rows)
    summary_path = DATA_DIR / "event_pattern_backtest_summary.csv"
    summary.to_csv(summary_path, index=False)

    trades_path = DATA_DIR / "event_pattern_backtest_trades.csv"
    if all_trades:
        pd.concat(all_trades, ignore_index=True).to_csv(trades_path, index=False)

    cost_str = ", ".join(f"{k} {v}%" for k, v in ROUND_TRIP_COST_PCT.items())
    print(f"Starting equity: ${STARTING_EQUITY:,.0f} | Position size: {POSITION_FRACTION:.0%} of equity/trade | "
          f"Round-trip cost: {cost_str}")
    print(f"[✔] Summary -> {summary_path}")
    print(f"[✔] Trade log -> {trades_path}")
    print()
    main_cols = ["pattern", "signals_found", "trades_taken", "win_rate", "avg_net_pct_per_trade",
                 "strategy_return_pct", "strategy_max_dd_pct", "buy_and_hold_return_pct",
                 "buy_and_hold_max_dd_pct", "beats_buy_and_hold"]
    print("=== Strategy vs. buy-and-hold ===")
    print(summary[main_cols].to_string(index=False))
    print()
    risk_cols = ["pattern", "strategy_return_per_dd", "buy_and_hold_return_per_dd", "beats_buy_and_hold_risk_adjusted"]
    print("=== Risk-adjusted (return / max drawdown) -- a fairer comparison for a low-frequency ===")
    print("=== event strategy against a benchmark that's just been in a multi-year bull run    ===")
    print(summary[risk_cols].to_string(index=False))
    print()
    robust_cols = ["pattern", "first_half_avg_net_pct", "first_half_win_rate",
                   "second_half_avg_net_pct", "second_half_win_rate", "consistent_sign"]
    print("=== Robustness: first half vs. second half of the same trade sequence ===")
    print(summary[robust_cols].to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
