"""Regression tests for the 2026-12-01 calendar timing fixes."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src" / "data_manager"))

from calendar_fetcher import CalendarFetcher  # noqa: E402
from calendar_gap_fill import ForexFactoryGapFiller  # noqa: E402
from historical_calendar_import import HistoricalCalendarImporter  # noqa: E402


def _row(time_text, currency, event, impact="red", dateline=None):
    attr = f' data-day-dateline="{dateline}"' if dateline else ""
    return (
        f'<tr class="calendar__row"{attr}>'
        f'<td class="calendar__time">{time_text}</td>'
        f'<td class="calendar__currency">{currency}</td>'
        f'<td class="calendar__impact"><span class="icon icon--ff-impact-{impact}"></span></td>'
        f'<td><span class="calendar__event-title">{event}</span></td></tr>'
    )


def test_gap_fill_carries_time_to_blank_cells(tmp_path):
    friday_midnight_utc = 1767916800  # 2026-01-09 00:00 UTC
    html = "<table>" + "".join([
        _row("1:30pm", "USD", "Average Hourly Earnings m/m", dateline=friday_midnight_utc),
        _row("", "USD", "Non-Farm Employment Change"),
        _row("", "USD", "Unemployment Rate"),
        _row("All Day", "EUR", "Some Summit"),
        _row("", "EUR", "Follows the all-day row"),
        _row("3:00pm", "USD", "Later Event"),
    ]) + "</table>"
    rows = ForexFactoryGapFiller(tmp_path / "x.csv")._parse_week_html(html)
    got = {r["event"]: r["timestamp"] for r in rows}

    assert got["Non-Farm Employment Change"] == pd.Timestamp("2026-01-09 13:30")
    assert got["Unemployment Rate"] == pd.Timestamp("2026-01-09 13:30")
    assert got["Later Event"] == pd.Timestamp("2026-01-09 15:00")
    assert "Some Summit" not in got and "Follows the all-day row" not in got


def test_gap_fill_resets_time_at_new_day(tmp_path):
    html = "<table>" + "".join([
        _row("1:30pm", "USD", "Day One", dateline=1767916800),
        _row("", "USD", "Blank On Next Day", dateline=1768003200),
    ]) + "</table>"
    rows = ForexFactoryGapFiller(tmp_path / "x.csv")._parse_week_html(html)
    assert [r["event"] for r in rows] == ["Day One"]


def test_fetcher_treats_feed_as_utc(tmp_path):
    f = CalendarFetcher(tmp_path / "x.csv")
    assert f._parse_timestamp("12-01-2026", "3:00pm") == pd.Timestamp("2026-12-01 15:00")


def _archive(rows):
    return pd.DataFrame(rows, columns=["DateTime", "Currency", "Impact", "Event"])


def test_importer_repairs_placeholder_nfp():
    hi = "High Impact Expected"
    rows = []
    # NFP history with real times: 17:00 Tehran (+03:30) = 13:30 UTC = 08:30 New York (winter).
    for d in ["2023-12-08", "2023-11-03", "2023-02-03", "2023-03-10"]:
        rows.append([f"{d}T17:00:00+03:30", "USD", hi, "Non-Farm Employment Change"])
    # Target day: NFP has a placeholder time; the only real 13:30 UTC row is CAD.
    rows += [
        ["2024-01-05T00:00:00+03:30", "USD", hi, "Non-Farm Employment Change"],
        ["2024-01-05T17:00:00+03:30", "CAD", hi, "Employment Change"],
        ["2024-01-05T13:00:00+03:30", "GBP", hi, "Construction PMI"],
    ]
    out, stats = HistoricalCalendarImporter("unused.csv").repair_archive(_archive(rows))
    nfp = out[(out.event == "Non-Farm Employment Change") & (out.timestamp.dt.year == 2024)]

    assert list(nfp.timestamp) == [pd.Timestamp("2024-01-05 13:30")]
    assert stats == {**stats, "placeholders": 1, "imputed": 1, "dropped": 0}
    assert list(out.columns) == ["timestamp", "currency", "impact", "event"]


def test_importer_fixes_stale_iran_dst_label():
    hi = "High Impact Expected"
    rows = [
        # 2023: page showed 16:00 Tehran (+03:30, no DST any more) = 12:30 UTC,
        # but the archive labels it +04:30.
        ["2023-05-05T16:00:00+04:30", "CAD", hi, "Employment Change"],
        # 2021: +04:30 was genuinely Tehran summer time -- must stay as is.
        ["2021-05-07T17:00:00+04:30", "CAD", hi, "Employment Change"],
    ]
    out, _ = HistoricalCalendarImporter("unused.csv").repair_archive(_archive(rows))
    assert sorted(out.timestamp) == [pd.Timestamp("2021-05-07 12:30"), pd.Timestamp("2023-05-05 12:30")]


def test_importer_rule_rejected_when_time_not_on_day():
    hi = "High Impact Expected"
    rows = [
        # Unemployment Rate rule says 08:30 New York, but nothing real happened at 13:30 UTC that day.
        ["2024-01-05T00:00:00+03:30", "USD", hi, "Unemployment Rate"],
        ["2024-01-05T13:00:00+03:30", "GBP", hi, "Construction PMI"],
    ]
    out, stats = HistoricalCalendarImporter("unused.csv").repair_archive(_archive(rows))
    assert "Unemployment Rate" not in set(out.event)
    assert stats["dropped"] == 1


def test_has_full_calendar(tmp_path):
    from calendar_builder import has_full_calendar

    missing = tmp_path / "none.csv"
    one_week = tmp_path / "week.csv"
    pd.DataFrame({"timestamp": ["2026-12-01 13:30", "2026-12-04 13:30"], "currency": "USD",
                  "impact": "high", "event": "X"}).to_csv(one_week, index=False)
    years = tmp_path / "years.csv"
    pd.DataFrame({"timestamp": ["2020-01-03 13:30", "2026-12-04 13:30"], "currency": "USD",
                  "impact": "high", "event": "X"}).to_csv(years, index=False)

    assert not has_full_calendar(missing)
    assert not has_full_calendar(one_week)   # weekly feed alone isn't a usable history
    assert has_full_calendar(years)


def test_validate_passes_on_real_calendar():
    """The committed calendar must pass the same checks the builder enforces."""
    from calendar_builder import validate

    path = Path(__file__).resolve().parents[1] / "data" / "calendar" / "event_history.csv"
    if not path.exists():  # not shipped in the public copy -- nothing to check
        import pytest
        pytest.skip("no event_history.csv (build it with scripts/rebuild_calendar.py)")
    ok, report = validate(path)
    assert ok, "\n".join(report)
