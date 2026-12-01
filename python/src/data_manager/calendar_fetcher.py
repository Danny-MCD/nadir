import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytz
import requests


class CalendarFetcher:
    """
    Populates the local economic calendar CSV from Forex Factory's public
    weekly calendar feed -- a plain XML feed with no login and no API key,
    used for years by free MT4/MT5 calendar indicators. Genuinely free,
    unlike every commercial calendar API checked before landing on this
    (Finnhub, EOD Historical Data, Trading Economics, and Financial Modeling
    Prep all gate their economic calendar specifically behind a paid plan,
    even where the rest of their API is free).

    Only ever fetches event TIMING and IMPACT LEVEL -- the same public,
    known-in-advance schedule information economic_calendar.py works with,
    never released values/outcomes (the feed's actual/forecast/previous
    fields are deliberately never read).

    The feed only ever covers the CURRENT week, so building real historical
    coverage happens by running this periodically (every orchestrator run
    is enough) -- each run appends whatever's new and deduplicates against
    what's already in event_history.csv, so nothing is lost between runs.
    """

    FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"

    # The feed's times are already GMT/UTC. Verified 2026-12-01: ISM
    # Manufacturing PMI (10:00 New York = 15:00 UTC) is listed as "3:00pm".
    # This used to be "America/New_York", which put every row added by this
    # fetcher 4-5 hours late (e.g. NFP 2026-08-07 at 16:30 instead of 12:30).
    SOURCE_TZ = "UTC"

    # Values this feed uses that don't represent an actual scheduled clock
    # time -- there's no real "minutes to event" for these, so they're
    # skipped rather than guessed at with a fake timestamp.
    NO_TIME_MARKERS = {"", "all day", "tentative", "day 1", "day 2"}

    def __init__(self, calendar_csv_path, feed_url=None, source_tz=None):
        self.calendar_csv_path = Path(calendar_csv_path)
        self.feed_url = feed_url or self.FEED_URL
        self.source_tz = pytz.timezone(source_tz or self.SOURCE_TZ)

    def fetch_and_update(self):
        response = requests.get(self.feed_url, timeout=15)
        if response.status_code != 200:
            raise ConnectionError(
                f"[Calendar Fetcher] Forex Factory feed returned HTTP {response.status_code}."
            )

        root = ET.fromstring(response.content)
        new_rows = self._map_events(root.findall("event"))
        added = self._append_dedup(new_rows)
        print(f"    [✔] Calendar fetch complete: {added} new event(s) added to {self.calendar_csv_path.name}")
        return added

    def _map_events(self, events):
        rows = []
        for e in events:
            title = (e.findtext("title") or "").strip()
            currency = (e.findtext("country") or "").strip().upper()
            impact = (e.findtext("impact") or "").strip().lower()
            date_str = (e.findtext("date") or "").strip()
            time_str = (e.findtext("time") or "").strip()

            if not (title and currency and date_str):
                continue

            timestamp = self._parse_timestamp(date_str, time_str)
            if timestamp is None:
                continue

            rows.append({
                "timestamp": timestamp,
                "currency": currency,
                "impact": impact if impact in ("high", "medium", "low") else "low",
                "event": title,
            })
        return rows

    def _parse_timestamp(self, date_str, time_str):
        """Combines the feed's separate date/time fields, interprets them in
        the feed's timezone (UTC by default), and returns naive UTC to match
        every other timestamp in this pipeline."""
        if time_str.lower() in self.NO_TIME_MARKERS:
            return None
        try:
            naive_local = datetime.strptime(f"{date_str} {time_str}", "%m-%d-%Y %I:%M%p")
        except ValueError:
            return None
        localized = self.source_tz.localize(naive_local)
        return localized.astimezone(pytz.utc).replace(tzinfo=None)

    def _append_dedup(self, new_rows):
        existing = pd.DataFrame(columns=["timestamp", "currency", "impact", "event"])
        if self.calendar_csv_path.exists():
            existing = pd.read_csv(self.calendar_csv_path, parse_dates=["timestamp"])

        incoming = pd.DataFrame(new_rows)
        if incoming.empty:
            return 0

        combined = incoming if existing.empty else pd.concat([existing, incoming], ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp", "currency", "event"], keep="first")
        combined = combined.sort_values("timestamp")

        self.calendar_csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(self.calendar_csv_path, index=False)

        return len(combined) - len(existing)
