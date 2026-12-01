"""Build (or rebuild) the full economic calendar, event_history.csv, and
validate it before it's used.

The calendar is OPTIONAL: it only feeds the Economic Calendar enrichment
module. It isn't shipped with the code because it's derived from Forex
Factory's calendar, which can't be redistributed -- each user builds their
own copy from the same free public sources:

  1. A community archive of Forex Factory's calendar, 2007 -> 2025-04-07
     (historical_calendar_import.py, ~65 MB download), with its broken
     placeholder/timezone times repaired.
  2. Forex Factory's calendar pages from the end of that archive to today
     (calendar_gap_fill.py, one request per week, ~2 s apart).
  3. This week's feed (calendar_fetcher.py).

The result is checked against release times known independently of the data
(NFP/CPI/jobless claims at 08:30 New York, no EUR/GBP before 05:00 UTC, every
month covered) and only replaces the existing file if every check passes.
Takes roughly 5-10 minutes.

Entry points: scripts/rebuild_calendar.py (command line), and the
orchestrator / build_dataset_noninteractive.py when the Economic Calendar
module is chosen but no full calendar exists yet.
"""
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

try:  # imported as data_manager.calendar_builder (orchestrator, build scripts)
    from data_manager.calendar_fetcher import CalendarFetcher
    from data_manager.calendar_gap_fill import ForexFactoryGapFiller
    from data_manager.historical_calendar_import import HistoricalCalendarImporter
except ImportError:  # data_manager/ itself on sys.path (scripts/rebuild_calendar.py, tests)
    from calendar_fetcher import CalendarFetcher
    from calendar_gap_fill import ForexFactoryGapFiller
    from historical_calendar_import import HistoricalCalendarImporter

COLUMNS = ["timestamp", "currency", "impact", "event"]
DEFAULT_GAP_START = "2025-03-31"   # overlaps the archive's last week
MIN_SPAN_DAYS = 365                # less than this isn't a usable history


def has_full_calendar(path):
    """True if `path` holds at least a year of events. A calendar built only
    from the weekly feed (one week) doesn't count."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        ts = pd.read_csv(path, usecols=["timestamp"], parse_dates=["timestamp"])["timestamp"]
    except Exception:
        return False
    return len(ts) > 0 and (ts.max() - ts.min()).days >= MIN_SPAN_DAYS


def validate(path):
    """Returns (passed, report_lines)."""
    d = pd.read_csv(path, parse_dates=["timestamp"])
    lines, ok = [], True

    def check(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        lines.append(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")

    check("columns", list(d.columns) == COLUMNS, list(d.columns))
    dup = d.duplicated(["timestamp", "currency", "event"])
    check("no exact duplicates", not dup.any(), int(dup.sum()))

    def ny(frame):
        return frame.timestamp.dt.tz_localize("UTC").dt.tz_convert("America/New_York")

    # NFP: always 08:30 New York, almost always a Friday, roughly monthly.
    nfp = d[(d.currency == "USD") & (d.event == "Non-Farm Employment Change")]
    nfp_ny = ny(nfp)
    at_830 = (nfp_ny.dt.strftime("%H:%M") == "08:30").mean()
    check("NFP at 08:30 New York", at_830 >= 0.99, f"{at_830:.1%} of {len(nfp)}")
    check("NFP on a Friday", (nfp_ny.dt.dayofweek == 4).mean() >= 0.9,
          f"{(nfp_ny.dt.dayofweek == 4).mean():.1%}")
    months = nfp.timestamp.dt.to_period("M")
    expected = pd.period_range(months.min(), d.timestamp.max().to_period("M") - 1, freq="M")
    missing = sorted(set(expected) - set(months))
    check("NFP every month", len(missing) <= 6,
          f"{len(missing)} month(s) missing: {[str(m) for m in missing[:12]]}")

    cpi = d[(d.currency == "USD") & (d.event == "CPI m/m")]
    share = (ny(cpi).dt.strftime("%H:%M") == "08:30").mean()
    check("US CPI m/m at 08:30 New York", share >= 0.99, f"{share:.1%} of {len(cpi)}")

    # Weekly jobless claims catch 1-hour shifts (e.g. a wrong DST offset) by year.
    claims = d[(d.currency == "USD") & (d.event == "Unemployment Claims")]
    cl_ny = ny(claims)
    by_year = (cl_ny.dt.strftime("%H:%M") == "08:30").groupby(cl_ny.dt.year).mean()
    check("US jobless claims at 08:30 New York (every year)", by_year.min() >= 0.95,
          f"worst year {by_year.idxmin()} at {by_year.min():.1%}")

    eu = d[d.currency.isin(["EUR", "GBP"])]
    early = (eu.timestamp.dt.hour < 5).groupby(eu.timestamp.dt.year).mean()
    check("EUR/GBP before 05:00 UTC", early.max() <= 0.05,
          f"worst year {early.idxmax()} at {early.max():.1%}")

    day = d.assign(day=d.timestamp.dt.date)
    high = day[day.impact == "high"].groupby(["day", "currency", "event"]).timestamp.nunique()
    check("high-impact events at one time per day", (high > 1).mean() <= 0.01,
          f"{(high > 1).sum()} of {len(high)}")

    per_month = d.groupby(d.timestamp.dt.to_period("M")).size()
    per_month = per_month[per_month.index < pd.Timestamp.now().to_period("M")]
    thin = per_month[per_month < 100]
    check("every month covered", len(thin) == 0, f"thin months: {thin.to_dict()}")

    lines.append(f"INFO  rows: {len(d)}, range {d.timestamp.min()} -> {d.timestamp.max()}")
    return ok, lines


def build_calendar(target_path, archive_csv_path=None, gap_start=DEFAULT_GAP_START,
                   dry_run=False, log=print):
    """Builds a fresh calendar next to `target_path`, validates it, and (unless
    dry_run) swaps it in, backing up any existing file as *.YYYYMMDD.bak.
    Returns True if validation passed."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / "_rebuild.csv"
    if tmp.exists():
        tmp.unlink()

    log("[1/4] Historical archive (with placeholder-time repair)")
    importer = HistoricalCalendarImporter(tmp)
    importer.import_archive(archive_csv_path)

    log("[2/4] Forex Factory pages from the end of the archive to today")
    start = datetime.strptime(gap_start, "%Y-%m-%d").date()
    ForexFactoryGapFiller(tmp).fill_gap(start, datetime.now(timezone.utc).date())

    log("[3/4] This week's feed (UTC)")
    try:
        CalendarFetcher(tmp).fetch_and_update()
    except Exception as e:  # the pages above already cover this week
        log(f"      feed skipped: {e}")

    log("[4/4] Validation")
    passed, report = validate(tmp)
    for line in report:
        log("      " + line)

    if not passed:
        log(f"Validation FAILED -- {target.name} left unchanged. Candidate kept at {tmp}")
        return False
    if dry_run:
        log(f"Dry run: validation passed, candidate at {tmp}")
        return True

    if target.exists():
        backup = target.with_name(f"{target.stem}.{date.today():%Y%m%d}.bak")
        shutil.copy2(target, backup)
        log(f"Backed up old file to {backup}")
    shutil.move(str(tmp), target)
    log(f"Calendar ready: {target}")
    return True
