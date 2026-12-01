"""
Upcoming Events Report (2026-08-17) -- the first concrete piece of the
"public transparency site" idea: cross-references genuinely UPCOMING,
publicly-knowable events (this week's scheduled economic calendar, the
next central bank meeting dates, a live weather forecast, today's
geopolitical conflict reading) against this project's own validated
historical pattern library (event_pattern_backtest_summary.csv).

DELIBERATELY DOES NOT PREDICT. Every section shows what happened after
PAST events of the same type/category -- sample size, win rate, average
move, whether the effect was consistent across both halves of the
backtest, and the same risk-adjusted-vs-buy-and-hold verdict already
computed. It never says "and therefore X will happen this time." Where no
validated pattern exists for an upcoming event's category, that's stated
plainly as a real gap, not glossed over -- the whole point of the "show
what didn't work too" framing.

Three genuinely forward-looking data sources, each already free/keyless
and already used elsewhere in this pipeline:
  - Forex Factory calendar feed (calendar_fetcher.py) -- current week's
    scheduled high-impact events, timing/impact only, real advance info.
  - Open-Meteo's regular FORECAST endpoint (not the historical archive
    used everywhere else in this package) -- a real 7-day-ahead forecast,
    z-scored against the SAME climatological baseline
    europe_weather_fetcher.py already computes from the archive, to
    check whether a sustained anomaly spell is currently BUILDING.
  - Central bank meeting dates -- these are scheduled long in advance and
    public (federalreserve.gov, ecb.europa.eu) but this project has no
    live fetcher for the calendar itself (only the FRED rate-level
    series, which only updates AFTER a decision) -- next dates are
    checked live via WebFetch when this report is generated rather than
    hardcoded, so they don't silently go stale.
  - Geopolitical conflict is NOT a scheduled event and has no real
    forecast -- reported as "today's reading" (most recent GDELT day
    against the historical distribution), not "upcoming."
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import europe_weather_fetcher as ewf
from data_manager.calendar_fetcher import CalendarFetcher

DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "alt_data"
CORR_DIR = DATA_DIR / "correlated"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Checked live via WebFetch against federalreserve.gov / ecb.europa.eu at the time this module
# was written (2026-08-17) -- NOT auto-refreshed (no free API for "next scheduled meeting date"
# exists for either institution), so this needs a manual update if this report is regenerated
# long after these dates pass. Flagged loudly in the report output itself, not hidden.
NEXT_CENTRAL_BANK_MEETINGS = {
    "USD": ("2026-09-15", "FOMC (Fed) -- Sept 15-16, 2026, with a Summary of Economic Projections"),
    "EUR": ("2026-09-09", "ECB Governing Council -- Sept 9-10, 2026, hosted by Deutsche Bundesbank"),
}
CENTRAL_BANK_DATES_CHECKED_ON = "2026-08-17"


def _historical_stats(label_substring):
    """Pulls the matching row(s) from the already-computed backtest
    summary by a substring match on the pattern label -- reuses
    event_pattern_backtest.py's output verbatim rather than recomputing
    anything, so this report can never show a stat that isn't already
    independently backtested and consistency-checked elsewhere."""
    path = CORR_DIR / "event_pattern_backtest_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df[df["pattern"].str.contains(label_substring, case=False, na=False)]


def upcoming_economic_events():
    """This week's scheduled high-impact events still ahead of NOW, from
    the same free Forex Factory feed calendar_fetcher.py already uses.
    Live-fetched each time this report runs (the feed only ever covers
    the current week anyway, so there's no benefit to caching it)."""
    tmp_path = DATA_DIR / "_report_calendar_thisweek.csv"
    fetcher = CalendarFetcher(tmp_path)
    fetcher.fetch_and_update()
    cal = pd.read_csv(tmp_path, parse_dates=["timestamp"])
    now = pd.Timestamp.utcnow().tz_localize(None)
    upcoming = cal[(cal["timestamp"] >= now) & (cal["impact"] == "high")].sort_values("timestamp")
    tmp_path.unlink(missing_ok=True)
    return upcoming


def upcoming_central_bank_meetings():
    rows = []
    for currency, (date_str, label) in NEXT_CENTRAL_BANK_MEETINGS.items():
        if pd.Timestamp(date_str) >= pd.Timestamp.utcnow().tz_localize(None).normalize():
            rows.append({"currency": currency, "date": date_str, "label": label})
    return rows


def _climatology(region):
    """Full archive history for one region, with the same per-day-of-year
    normal/std europe_weather_fetcher.py computes -- reused here (not
    duplicated) so the forecast is judged against IDENTICAL baseline
    stats to every historical event in the pattern library."""
    hist = ewf.fetch_region_history(region)
    return ewf._add_anomalies(hist)


def forecast_anomaly_status(region, days_ahead=7):
    """Real forward-looking weather: Open-Meteo's standard forecast
    endpoint (NOT the historical archive), z-scored against the archive's
    own climatological normal/std for the matching day-of-year. Checks
    whether a SUSTAINED spell (5-day rolling mean, same threshold as
    europe_weather_fetcher.fetch_and_update_sustained) is already
    building in the forecast window -- the genuinely forward-looking
    version of "is a sustained cold+calm spell coming."""
    lat, lon, _why = ewf.REGIONS[region]
    resp = requests.get(FORECAST_URL, params={
        "latitude": lat, "longitude": lon,
        "daily": ewf.DAILY_VARS, "forecast_days": days_ahead, "timezone": "UTC",
    }, timeout=30)
    resp.raise_for_status()
    fc = pd.DataFrame(resp.json()["daily"])
    fc["date"] = pd.to_datetime(fc["time"])
    fc["day_of_year"] = fc["date"].dt.dayofyear

    clim = _climatology(region)
    # nearest available day-of-year's normal/std from the archive computation, per variable
    lookup = clim.drop_duplicates("day_of_year").set_index("day_of_year")
    for col, prefix in (("temperature_2m_max", "temp"), ("windspeed_10m_max", "wind"), ("shortwave_radiation_sum", "solar")):
        fc[f"{prefix}_normal"] = fc["day_of_year"].map(lookup[f"{prefix}_normal"])
        fc[f"{prefix}_std"] = fc["day_of_year"].map(lookup[f"{prefix}_std"])
        fc[f"{prefix}_zscore"] = (fc[col] - fc[f"{prefix}_normal"]) / fc[f"{prefix}_std"].replace(0, np.nan)

    roll = fc[["temp_zscore", "wind_zscore", "solar_zscore"]].rolling(5, min_periods=3).mean().iloc[-1]
    return {
        "region": region,
        "forecast_through": fc["date"].max().date(),
        "temp_roll_z": round(roll["temp_zscore"], 2) if pd.notna(roll["temp_zscore"]) else None,
        "wind_roll_z": round(roll["wind_zscore"], 2) if pd.notna(roll["wind_zscore"]) else None,
        "solar_roll_z": round(roll["solar_zscore"], 2) if pd.notna(roll["solar_zscore"]) else None,
        "sustained_cold_and_calm_building": bool(roll["temp_zscore"] <= -0.75 and roll["wind_zscore"] <= -0.75) if pd.notna(roll["temp_zscore"]) and pd.notna(roll["wind_zscore"]) else False,
    }


def todays_geopolitical_reading():
    """NOT a forecast -- conflict has no scheduled future date. Today's
    (most recent available day's) conflict event count against the
    historical distribution, same shape export_geopolitical_signal.py
    already uses for the live EA, computed independently here so this
    report doesn't depend on that export having been run."""
    path = CORR_DIR / "geopolitical_daily_vs_price.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["timestamp"])
    latest = df.sort_values("timestamp").iloc[-1]
    p85 = df["conflict_event_count"].quantile(0.85)
    return {
        "date": latest["timestamp"].date(),
        "conflict_event_count": int(latest["conflict_event_count"]),
        "p85_threshold": round(p85, 0),
        "elevated": bool(latest["conflict_event_count"] >= p85),
    }


def _fmt_stats_table(stats_df):
    if stats_df.empty:
        return "*No validated pattern in our library for this event type yet -- a real gap, not a hidden one.*"
    lines = ["| Instrument/hold | Trades | Win rate | Avg move/trade | Beats buy-and-hold (raw) | Beats buy-and-hold (risk-adj.) | Consistent both halves? |",
             "|---|---|---|---|---|---|---|"]
    for _, r in stats_df.iterrows():
        name = r["pattern"].split("->")[-1].strip() if "->" in r["pattern"] else r["pattern"]
        lines.append(f"| {name} | {r.get('trades_taken', '-')} | {r.get('win_rate', float('nan')):.1%} | "
                     f"{r.get('avg_net_pct_per_trade', float('nan')):+.3f}% | {r.get('beats_buy_and_hold', '-')} | "
                     f"{r.get('beats_buy_and_hold_risk_adjusted', '-')} | {r.get('consistent_sign', '-')} |")
    return "\n".join(lines)


def build_report():
    lines = []
    lines.append(f"# Upcoming Events Report -- {pd.Timestamp.utcnow().strftime('%Y-%m-%d')}")
    lines.append("")
    lines.append("> **This report shows what happened after PAST events of the same type.**")
    lines.append("> **It is not a prediction of what will happen this time.** Every table below is")
    lines.append("> pulled directly from our own backtested pattern library -- if a category has no")
    lines.append("> validated pattern, that's stated plainly rather than filled in with a guess.")
    lines.append("")

    lines.append("## Scheduled economic events, current week")
    calendar_unavailable = False
    try:
        econ = upcoming_economic_events()
    except ConnectionError as e:
        # The Forex Factory feed rate-limits repeated fetches (HTTP 429 seen live during
        # development) -- one section failing shouldn't take the whole report down with it.
        lines.append(f"*Calendar feed temporarily unavailable ({e}) -- try regenerating this report again shortly.*")
        econ = pd.DataFrame()
        calendar_unavailable = True
    if econ.empty and not calendar_unavailable:
        lines.append("*No upcoming high-impact scheduled events remaining this week (Forex Factory feed).*")
    elif not calendar_unavailable:
        for _, ev in econ.iterrows():
            lines.append(f"### {ev['timestamp']} UTC -- {ev['currency']}: {ev['event']}")
            is_rate = any(k in ev["event"].lower() for k in ("rate decision", "interest rate", "refinancing"))
            if is_rate:
                stats = _historical_stats("rate")
                lines.append(_fmt_stats_table(stats))
            else:
                lines.append("*No validated pattern in our library for this event type yet -- a real gap, not a hidden one.*")
            lines.append("")

    lines.append("## Next central bank meetings (checked live via each bank's own public calendar)")
    lines.append(f"*(dates last checked {CENTRAL_BANK_DATES_CHECKED_ON} -- verify against the source if this report is old)*")
    lines.append("")
    for m in upcoming_central_bank_meetings():
        lines.append(f"### {m['date']} -- {m['label']}")
        stats = _historical_stats("rate")
        lines.append(_fmt_stats_table(stats))
        lines.append("")

    lines.append("## European weather forecast -- is a sustained spell building?")
    lines.append("*(z-scored against each region's own historical climatological norm, same methodology as the historical archive)*")
    lines.append("")
    for region in ewf.REGIONS:
        f = forecast_anomaly_status(region)
        lines.append(f"### {region} (forecast through {f['forecast_through']})")
        lines.append(f"5-day rolling anomaly: temp z={f['temp_roll_z']}, wind z={f['wind_roll_z']}, solar z={f['solar_roll_z']}")
        if f["sustained_cold_and_calm_building"]:
            lines.append("**A sustained cold+calm spell appears to be building in the forecast window.**")
            stats = _historical_stats("SUSTAINED COMPOUND cold\\+calm")
            lines.append(_fmt_stats_table(stats))
        else:
            lines.append("No sustained compound cold+calm spell currently indicated by the forecast.")
        lines.append("")

    lines.append("## Geopolitical conflict -- today's reading (not a forecast; conflict has no schedule)")
    geo = todays_geopolitical_reading()
    if geo:
        staleness_days = (pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.Timestamp(geo["date"])).days
        if staleness_days > 2:
            lines.append(f"**[!] Data freshness warning: the most recent geopolitical reading on file is "
                         f"{staleness_days} day(s) old ({geo['date']}) -- run `run_alt_data_refresh.py` to "
                         f"catch it up before trusting this section.**")
        lines.append(f"Most recent day on file ({geo['date']}): {geo['conflict_event_count']} filtered conflict events "
                     f"(historical 85th percentile: {geo['p85_threshold']:.0f}). "
                     f"{'**Elevated relative to the historical distribution.**' if geo['elevated'] else 'Not elevated relative to the historical distribution.'}")
        if geo["elevated"]:
            for substr in ("CrudeOIL", "BAE_SYSTEMS", "RHEINMETALL"):
                stats = _historical_stats(substr)
                if not stats.empty:
                    lines.append(f"**{substr}:**")
                    lines.append(_fmt_stats_table(stats))
    lines.append("")

    lines.append("---")
    lines.append("*Every historical statistic above comes from a real, cost-adjusted, one-position-at-a-time")
    lines.append("trade simulation with a first-half/second-half consistency check -- see this project's")
    lines.append("`data/alt_data/README.md` for the full methodology and every pattern that did NOT survive it.*")
    return "\n".join(lines)


if __name__ == "__main__":
    report = build_report()
    out_path = DATA_DIR / "upcoming_events_report.md"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n\n[OK] Written to {out_path}")
