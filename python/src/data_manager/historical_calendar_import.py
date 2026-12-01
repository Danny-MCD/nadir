from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path

import pandas as pd
import pytz
import requests


class HistoricalCalendarImporter:
    """
    One-time bulk backfill of event_history.csv from a free, MIT-licensed,
    community-maintained archive of Forex Factory's calendar covering
    2007-01-01 through 2025-04-07 (Ehsanrs2/Forex_Factory_Calendar on
    Hugging Face -- public, no login, no token). Distinct from
    calendar_fetcher.py's ongoing weekly refresh: that only ever sees the
    CURRENT week, so it can't backfill years of history on its own -- this
    is the one-off complement that does, meant to be run once (or again
    later if a newer archive revision appears), not every pipeline pass.

    Only imports event TIMING and IMPACT LEVEL, exactly like
    calendar_fetcher.py -- the archive's Actual/Forecast/Previous columns
    (the released values) are deliberately never read.

    PLACEHOLDER TIMES (found 2026-12-01): about 30% of the archive's rows
    carry a fake local time of 00:00 (+03:30/+04:30). Forex Factory prints a
    clock time only on the first event of each time slot, and the archive's
    scraper wrote midnight for every other event in the slot, so taken at
    face value these rows land at ~20:30 UTC the day BEFORE (e.g. NFP
    2024-01-05 13:30 UTC came out as 2024-01-04 20:30). The original slot
    order isn't preserved, so the real time is recovered instead from two
    facts: (1) it must equal one of the real times shown on the same day,
    and (2) releases recur at a fixed local time in the issuer's own
    timezone. See _repair_placeholder_times. Rows that can't be placed with
    confidence are DROPPED rather than guessed.
    """

    ARCHIVE_URL = "https://huggingface.co/datasets/Ehsanrs2/Forex_Factory_Calendar/resolve/main/forex_factory_cache.csv"

    # The archive's own impact labels, collapsed to this pipeline's 3-level
    # schema. "Non-Economic" (bank holidays, etc.) is intentionally dropped --
    # that's holiday_calendar.py's job, not a scheduled-impact economic event.
    IMPACT_MAP = {
        "high impact expected": "high",
        "medium impact expected": "medium",
        "low impact expected": "low",
    }

    # Timezone each currency's releases are scheduled in. Release clock times
    # are stable in THIS timezone across DST changes (NFP is always 08:30 in
    # New York), which is what makes the placeholder repair possible.
    ISSUER_TZ = {
        "USD": "America/New_York", "CAD": "America/Toronto", "EUR": "Europe/Berlin",
        "GBP": "Europe/London", "JPY": "Asia/Tokyo", "AUD": "Australia/Sydney",
        "NZD": "Pacific/Auckland", "CHF": "Europe/Zurich", "CNY": "Asia/Shanghai",
    }

    # Official issuer-local release times (minutes after midnight) for
    # companion releases that never appear with their own time in the
    # archive, or whose schedule changed. Each entry is a list of
    # (effective_from, minutes); the latest effective_from on or before the
    # event's date applies. A rule is only used when that time is also one of
    # the real times on that day -- otherwise the row is dropped.
    RELEASE_TIME_RULES = {
        ("USD", "Unemployment Rate"): [("2000-01-01", 8 * 60 + 30)],     # BLS Employment Situation
        ("USD", "Retail Sales m/m"): [("2000-01-01", 8 * 60 + 30)],      # Census
        ("USD", "CPI m/m"): [("2000-01-01", 8 * 60 + 30)],               # BLS
        ("USD", "Trade Balance"): [("2000-01-01", 8 * 60 + 30)],         # Census/BEA
        ("CAD", "Unemployment Rate"): [("2000-01-01", 8 * 60 + 30)],     # StatCan LFS
        ("CAD", "Trade Balance"): [("2000-01-01", 8 * 60 + 30)],
        ("CAD", "Median CPI y/y"): [("2000-01-01", 8 * 60 + 30)],
        ("CAD", "Trimmed CPI y/y"): [("2000-01-01", 8 * 60 + 30)],
        ("CAD", "Overnight Rate"): [("2000-01-01", 10 * 60)],            # Bank of Canada
        ("AUD", "Unemployment Rate"): [("2000-01-01", 11 * 60 + 30)],    # ABS
        ("AUD", "Trimmed Mean CPI q/q"): [("2000-01-01", 11 * 60 + 30)],
        ("NZD", "Retail Sales m/m"): [("2000-01-01", 10 * 60 + 45)],     # Stats NZ
        ("NZD", "Unemployment Rate"): [("2000-01-01", 10 * 60 + 45)],
        ("EUR", "German Flash Services PMI"): [("2000-01-01", 9 * 60 + 30)],
        ("GBP", "Flash Services PMI"): [("2000-01-01", 9 * 60 + 30)],
        # Votes came out with the minutes (09:30) until Aug 2015, then with
        # the decision itself (12:00).
        ("GBP", "MPC Official Bank Rate Votes"): [("2000-01-01", 9 * 60 + 30), ("2015-08-06", 12 * 60)],
    }

    IRAN_DST_ABOLISHED = "2022-09-22"            # first date Tehran stayed on +03:30 year-round
    HISTORY_WINDOW = pd.Timedelta(days=3 * 365)  # schedules change; prefer recent evidence
    STABLE_SHARE = 0.9                           # full-history fallback only for very regular events

    def __init__(self, calendar_csv_path, archive_url=None):
        self.calendar_csv_path = Path(calendar_csv_path)
        self.archive_url = archive_url or self.ARCHIVE_URL

    def import_archive(self, archive_csv_path=None):
        """archive_csv_path: optional local copy of the archive (skips the download)."""
        if archive_csv_path:
            text = Path(archive_csv_path).read_text(encoding="utf-8")
        else:
            print("    [>] Downloading historical archive (~65MB, may take a minute)...")
            response = requests.get(self.archive_url, timeout=180)
            if response.status_code != 200:
                raise ConnectionError(
                    f"[Historical Calendar Import] Archive download returned HTTP {response.status_code}."
                )
            text = response.text

        raw = pd.read_csv(StringIO(text), usecols=["DateTime", "Currency", "Impact", "Event"])
        new_df, stats = self.repair_archive(raw)
        self.last_repair_stats = stats
        print(f"    [i] Placeholder times: {stats['placeholders']} found, {stats['imputed']} repaired, "
              f"{stats['dropped']} dropped (couldn't be placed confidently).")
        added = self._append_dedup(new_df)
        print(f"    [✔] Historical import complete: {added} new event(s) added to {self.calendar_csv_path.name}")
        return added

    def repair_archive(self, raw):
        """Raw archive rows -> (clean timestamp/currency/impact/event frame, stats dict)."""
        raw = raw.copy()
        raw["impact"] = raw["Impact"].astype(str).str.strip().str.lower().map(self.IMPACT_MAP)
        raw = raw.dropna(subset=["impact", "DateTime", "Currency", "Event"])
        raw["Currency"] = raw["Currency"].str.upper().str.strip()
        raw["Event"] = raw["Event"].str.strip()

        # Each row carries an explicit UTC offset (the page was rendered in
        # Tehran time). Iran abolished DST after 2022-09-21, but the archive
        # still labels later summer rows +04:30 while the page showed +03:30
        # clock times -- taken literally they land 1 hour early (verified:
        # US jobless claims hit 08:30 New York in 0% of 2023-24 "+04:30" rows
        # vs 100% in every other year/label).
        after_dst_abolished = raw["DateTime"].str[:10] >= self.IRAN_DST_ABOLISHED
        stale = after_dst_abolished & raw["DateTime"].str.endswith("+04:30")
        raw.loc[stale, "DateTime"] = raw.loc[stale, "DateTime"].str[:-6] + "+03:30"

        # With that fixed, real-time rows convert correctly to UTC.
        raw["utc"] = pd.to_datetime(raw["DateTime"], utc=True, errors="coerce")
        raw = raw.dropna(subset=["utc"])
        raw["page_date"] = pd.to_datetime(raw["DateTime"].str[:10])
        raw["page_offset"] = raw["DateTime"].str[-6:]
        raw["placeholder"] = raw["DateTime"].str[11:19] == "00:00:00"

        real = raw[~raw["placeholder"]].copy()
        repaired = self._repair_placeholder_times(raw, real)

        parts = [real.assign(timestamp=real["utc"].dt.tz_localize(None))]
        if len(repaired):
            parts.append(repaired)
        out = pd.concat(parts, ignore_index=True)
        out = out.rename(columns={"Currency": "currency", "Event": "event"})[
            ["timestamp", "currency", "impact", "event"]
        ]
        n_ph = int(raw["placeholder"].sum())
        stats = {"placeholders": n_ph, "imputed": len(repaired), "dropped": n_ph - len(repaired),
                 "repair_reasons": repaired["reason"].value_counts().to_dict() if len(repaired) else {}}
        return out, stats

    def _repair_placeholder_times(self, raw, real):
        """Placeholder rows -> rows with a recovered UTC timestamp (unresolvable rows omitted)."""
        real = real[real["Currency"].isin(self.ISSUER_TZ)].copy()
        real["local_min"] = [
            self._local_minutes(u, c) for u, c in zip(real["utc"], real["Currency"])
        ]
        history = {k: g.sort_values("page_date")[["page_date", "local_min"]]
                   for k, g in real.groupby(["Currency", "Event"])}
        stable = {k: g["local_min"].value_counts(normalize=True).iloc[0] >= self.STABLE_SHARE
                  for k, g in history.items()}
        real_utc_by_day = real.groupby("page_date")["utc"].apply(list).to_dict()

        out = []
        placeholders = raw[raw["placeholder"] & raw["Currency"].isin(self.ISSUER_TZ)]
        for r in placeholders.itertuples():
            day_utcs = real_utc_by_day.get(r.page_date, [])
            candidates = {self._local_minutes(u, r.Currency) for u in day_utcs}
            minutes, reason = self._choose_time(r.Currency, r.Event, r.page_date, candidates, history, stable)
            if minutes is None:
                continue
            ts = self._local_to_utc(r.page_date, r.page_offset, r.Currency, minutes)
            if ts is None:
                continue
            out.append({"timestamp": ts, "Currency": r.Currency, "impact": r.impact,
                        "Event": r.Event, "reason": reason})
        return pd.DataFrame(out, columns=["timestamp", "Currency", "impact", "Event", "reason"])

    def _choose_time(self, currency, event, page_date, candidates, history, stable):
        if not candidates:
            return None, "no-candidates"

        rule = self.RELEASE_TIME_RULES.get((currency, event))
        if rule:
            applicable = [m for start, m in rule if pd.Timestamp(start) <= page_date]
            if applicable and applicable[-1] in candidates:
                return applicable[-1], "rule"
            return None, "rule-rejected"

        g = history.get((currency, event))
        if g is None:
            return None, "no-history"

        recent = g[(g["page_date"] - page_date).abs() <= self.HISTORY_WINDOW]
        if len(recent) >= 3:
            for n_neighbours, min_share in ((24, 0.5), (8, 0.6)):
                best = self._vote(recent, page_date, candidates, n_neighbours, min_share)
                if best is not None:
                    return best, "recent-history"

        if len(g) >= 3 and stable[(currency, event)]:
            best = self._vote(g, page_date, candidates, 24, 0.5)
            if best is not None:
                return best, "stable-history"
        return None, "unresolved"

    @staticmethod
    def _vote(g, page_date, candidates, n_neighbours, min_share):
        near = g.iloc[(g["page_date"] - page_date).abs().argsort()[:n_neighbours]]
        counts = near["local_min"].value_counts()
        n, best = max((counts.get(c, 0), c) for c in candidates)
        return best if n / len(near) >= min_share else None

    def _local_minutes(self, utc_ts, currency):
        local = utc_ts.tz_convert(self.ISSUER_TZ[currency])
        return local.hour * 60 + local.minute

    def _local_to_utc(self, page_date, page_offset, currency, minutes):
        """Issuer-local clock time -> naive UTC, picking the issuer-local date
        whose date in the archive's page timezone equals the archive's date."""
        tz = pytz.timezone(self.ISSUER_TZ[currency])
        sign = 1 if page_offset[0] == "+" else -1
        offset = sign * timedelta(hours=int(page_offset[1:3]), minutes=int(page_offset[4:6]))
        for shift in (0, -1, 1):
            d = page_date + timedelta(days=shift)
            local = tz.localize(datetime(d.year, d.month, d.day) + timedelta(minutes=minutes))
            utc = local.astimezone(pytz.utc).replace(tzinfo=None)
            if (utc + offset).date() == page_date.date():
                return pd.Timestamp(utc)
        return None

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
    path_input = input(f"Calendar CSV path to backfill [Default: {default_path}] ➔ ").strip()
    importer = HistoricalCalendarImporter(calendar_csv_path=path_input or default_path)
    importer.import_archive()
