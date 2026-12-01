import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup


class ForexFactoryGapFiller:
    """
    Fills a specific date-range gap in event_history.csv by scraping Forex
    Factory's own public calendar page week by week -- the same page a
    human visitor sees, confirmed to be plain server-rendered HTML (no
    JavaScript/Selenium needed).

    More fragile than the other two calendar sources here (a live scraper
    against markup that could change someday, vs. a stable feed or a static
    archive), so this is meant for a bounded, one-time backfill of a known
    gap -- not something to run on every pipeline pass. Rate-limited
    between requests so it doesn't hammer Forex Factory's servers.

    Each day block on the page carries an exact UTC epoch
    (`data-day-dateline`, the day's local midnight moment) on its first
    event row -- anchoring every row's parsed clock-time offset to that
    sidesteps guessing which timezone the page happened to render in.

    Only imports event TIMING and IMPACT LEVEL -- never actual/forecast/
    previous values, same principle as calendar_fetcher.py and
    historical_calendar_import.py.
    """

    BASE_URL = "https://www.forexfactory.com/calendar"
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    }

    # Grey/"Non-Economic" rows (bank holidays, etc.) are intentionally
    # excluded -- that's holiday_calendar.py's job, not a scheduled-impact
    # economic event.
    IMPACT_CLASS_MAP = {
        "icon--ff-impact-red": "high",
        "icon--ff-impact-ora": "medium",
        "icon--ff-impact-yel": "low",
    }

    def __init__(self, calendar_csv_path, request_delay_seconds=2.0):
        self.calendar_csv_path = Path(calendar_csv_path)
        self.request_delay_seconds = request_delay_seconds

    def fill_gap(self, start_date, end_date):
        """start_date/end_date: datetime.date. Walks week by week (Forex
        Factory's calendar page is organized Mon-Sun)."""
        all_rows = []
        current = start_date
        week_count = 0
        while current <= end_date:
            week_param = f"{current.strftime('%b').lower()}{current.day}.{current.year}"
            rows = self._fetch_week(week_param)
            all_rows.extend(rows)
            week_count += 1
            print(f"    [>] Week of {current.isoformat()}: {len(rows)} usable event(s) "
                  f"(running total {len(all_rows)})")
            current += timedelta(days=7)
            if current <= end_date:
                time.sleep(self.request_delay_seconds)

        if not all_rows:
            print("    [!] No events scraped -- nothing to add.")
            return 0

        new_df = pd.DataFrame(all_rows)
        added = self._append_dedup(new_df)
        print(f"    [✔] Gap-fill complete: {week_count} week(s) scraped, "
              f"{added} new event(s) added to {self.calendar_csv_path.name}")
        return added

    def _fetch_week(self, week_param):
        try:
            response = requests.get(
                self.BASE_URL, params={"week": week_param}, headers=self.HEADERS, timeout=20
            )
        except requests.RequestException as e:
            print(f"    [!] Week {week_param}: request failed ({e}), skipping.")
            return []
        if response.status_code != 200:
            print(f"    [!] Week {week_param}: HTTP {response.status_code}, skipping.")
            return []

        return self._parse_week_html(response.text)

    def _parse_week_html(self, html):
        soup = BeautifulSoup(html, "html.parser")
        rows = []
        current_day_epoch = None
        # Forex Factory prints a clock time only on the FIRST event of each
        # time slot; later events in the same slot have an empty time cell.
        # Those rows share the previous row's time, so it's carried forward
        # (reset at each new day). Skipping them silently lost NFP, CPI,
        # Unemployment Rate, etc. whenever they shared a slot.
        last_offset = None

        for tr in soup.select("tr.calendar__row"):
            row_classes = tr.get("class", [])
            dateline = tr.get("data-day-dateline")
            if dateline:
                current_day_epoch = int(dateline)
                last_offset = None
            if "calendar__row--day-breaker" in row_classes or current_day_epoch is None:
                continue

            time_cell = tr.select_one("td.calendar__time")
            currency_cell = tr.select_one("td.calendar__currency")
            event_cell = tr.select_one("span.calendar__event-title")
            impact_icon = tr.select_one("td.calendar__impact span.icon")

            if not (time_cell and currency_cell and event_cell):
                continue

            currency = currency_cell.get_text(strip=True).upper()
            event_name = event_cell.get_text(strip=True)
            impact_class = next(
                (c for c in (impact_icon.get("class") if impact_icon else []) if c.startswith("icon--ff-impact-")),
                None,
            )
            impact = self.IMPACT_CLASS_MAP.get(impact_class)

            time_text = time_cell.get_text(strip=True)
            if time_text:
                # A non-empty cell starts a new slot -- including "All Day" /
                # "Tentative", which have no real clock time (offset None).
                last_offset = self._parse_time_offset(time_text)
            offset = last_offset

            if not (currency and event_name and impact):
                continue
            if offset is None:
                continue

            timestamp = datetime.fromtimestamp(current_day_epoch, tz=timezone.utc) + offset
            rows.append({
                "timestamp": timestamp.replace(tzinfo=None),
                "currency": currency,
                "impact": impact,
                "event": event_name,
            })
        return rows

    @staticmethod
    def _parse_time_offset(time_text):
        """None for anything without a real clock time (All Day, Tentative, etc.)."""
        match = re.match(r"^(\d{1,2}):(\d{2})(am|pm)$", time_text.strip().lower())
        if not match:
            return None
        hour, minute, meridiem = int(match.group(1)), int(match.group(2)), match.group(3)
        if meridiem == "am" and hour == 12:
            hour = 0
        elif meridiem == "pm" and hour != 12:
            hour += 12
        return timedelta(hours=hour, minutes=minute)

    def _append_dedup(self, new_df):
        existing = pd.DataFrame(columns=["timestamp", "currency", "impact", "event"])
        if self.calendar_csv_path.exists():
            existing = pd.read_csv(self.calendar_csv_path, parse_dates=["timestamp"])

        combined = new_df if existing.empty else pd.concat([existing, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp", "currency", "event"], keep="first")
        combined = combined.sort_values("timestamp").reset_index(drop=True)

        self.calendar_csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(self.calendar_csv_path, index=False)
        return len(combined) - len(existing)


if __name__ == "__main__":
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    default_path = Path(__file__).resolve().parents[3] / "data" / "calendar" / "event_history.csv"
    path_input = input(f"Calendar CSV path [Default: {default_path}] ➔ ").strip()
    csv_path = Path(path_input) if path_input else default_path

    today = datetime.now(timezone.utc).date()
    default_start = today - timedelta(days=90)
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path, parse_dates=["timestamp"])
        if not existing_df.empty:
            # Suggest starting the day after the largest real gap in the current file.
            sorted_ts = existing_df["timestamp"].sort_values()
            gaps = sorted_ts.diff()
            if gaps.max() > pd.Timedelta(days=30):
                gap_end_idx = gaps.idxmax()
                default_start = sorted_ts.loc[gap_end_idx - 1].date() + timedelta(days=1) if gap_end_idx > 0 else default_start

    start_input = input(f"Start date, YYYY-MM-DD [Default: {default_start.isoformat()}] ➔ ").strip()
    end_input = input(f"End date, YYYY-MM-DD [Default: {today.isoformat()}] ➔ ").strip()

    start = datetime.strptime(start_input, "%Y-%m-%d").date() if start_input else default_start
    end = datetime.strptime(end_input, "%Y-%m-%d").date() if end_input else today

    n_weeks = (end - start).days // 7 + 1
    print(f"This will scrape ~{n_weeks} week(s) from Forex Factory, ~2s apart "
          f"(~{n_weeks * 2} seconds). Ctrl+C to cancel.")

    filler = ForexFactoryGapFiller(calendar_csv_path=csv_path)
    filler.fill_gap(start, end)
