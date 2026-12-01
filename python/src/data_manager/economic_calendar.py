import json
import numpy as np
import pandas as pd
from pathlib import Path


class EconomicCalendarFeatures:
    """
    Stamps knowledge of SCHEDULED high-impact economic events onto a dataset.

    Only ever uses event TIMING and IMPACT LEVEL, both public and known well in
    advance -- never the released value/outcome (that genuinely would leak).
    This is the same principle already used by sess_mins_to_london /
    sess_mins_to_ny in quantum_feature_engineer.py: "time to a scheduled future
    event" isn't leakage when the event's time was known ahead of it happening.

    Agnostic to symbol: currencies of interest are derived from the symbol code
    itself (EURUSD -> EUR, USD), not a hardcoded pair list, so this works for
    any 6-letter FX symbol the calendar CSV has coverage for.

    See data/calendar/README.md for the expected CSV schema and where to
    source real historical event data.
    """

    DEFAULT_IMPACT_WEIGHTS = {"high": 3, "medium": 2, "low": 1}

    def __init__(self, target_symbol, calendar_csv_path, relevant_currencies=None,
                 event_window_minutes=60, lookahead_hours=24, impact_weights=None,
                 event_move_window_minutes=60):
        self.symbol = target_symbol.upper()
        self.calendar_csv_path = Path(calendar_csv_path)
        self.relevant_currencies = relevant_currencies or self._infer_currencies(self.symbol)
        self.event_window_minutes = event_window_minutes
        self.lookahead_hours = lookahead_hours
        self.impact_weights = impact_weights or self.DEFAULT_IMPACT_WEIGHTS
        self.event_move_window_minutes = event_move_window_minutes

    @staticmethod
    def _infer_currencies(symbol):
        """A standard 6-letter FX symbol is two 3-letter ISO currency codes
        back to back (EURUSD -> EUR, USD). Works for any pair without
        hardcoding a currency list; falls back to the whole symbol string
        for anything that doesn't fit that shape (e.g. an index/CFD ticker),
        so it degrades gracefully instead of raising."""
        if len(symbol) == 6 and symbol.isalpha():
            return [symbol[:3], symbol[3:]]
        return [symbol]

    def _load_calendar(self):
        if not self.calendar_csv_path.exists():
            raise FileNotFoundError(
                f"[Economic Calendar] No calendar file at {self.calendar_csv_path}. "
                f"See data/calendar/README.md for the expected format and where to source one."
            )
        cal = pd.read_csv(self.calendar_csv_path)
        cal.columns = [c.lower().strip() for c in cal.columns]
        required = {'timestamp', 'currency', 'impact', 'event'}
        missing = required - set(cal.columns)
        if missing:
            raise ValueError(f"[Economic Calendar] CSV is missing required column(s): {missing}")

        cal['timestamp'] = pd.to_datetime(cal['timestamp'], errors='coerce')
        cal = cal.dropna(subset=['timestamp'])
        cal['currency'] = cal['currency'].astype(str).str.upper().str.strip()
        cal['impact'] = cal['impact'].astype(str).str.lower().str.strip()
        cal['impact_weight'] = cal['impact'].map(self.impact_weights).fillna(0)

        cal = cal[cal['currency'].isin(self.relevant_currencies)].sort_values('timestamp').reset_index(drop=True)
        return cal

    def _add_event_type_history(self, cal, df):
        """Adds a walk-forward, point-in-time-safe historical average realized
        move (ATR-normalized if 'atr' is present, else raw price) per event
        TYPE (grouped by the 'event' name -- e.g. every "Non-Farm Payrolls"
        occurrence). The average attached to event i only ever uses
        occurrences 0..i-1 of that SAME event name, sorted by time -- never
        the event's own outcome or anything after it. This is what gives the
        model a magnitude prior ("NFP-type events have historically moved
        this pair by about X ATR") without ever touching the current
        occurrence's released value.

        Requires 'close' in df; degrades to an all-NaN column (feature simply
        carries no signal) if that's not available, rather than failing.
        """
        if 'close' not in df.columns:
            cal['historical_avg_move'] = np.nan
            return cal

        # Vectorized replacement for what used to be one .loc slice per
        # calendar event (thousands of Python-level iterations -- ~15+
        # minutes for a full 10-year, both-currencies calendar). merge_asof
        # does the same "nearest point in time" lookups in one C-level pass
        # against the whole price series instead, verified bit-identical
        # against the old per-event loop including its edge cases (event
        # before all price history, no price update inside the window e.g.
        # a weekend gap, zero/missing ATR).
        window = pd.Timedelta(minutes=self.event_move_window_minutes)
        price = df[['close']].sort_index().reset_index()
        price.columns = ['_ptime', 'close']
        has_atr = 'atr' in df.columns
        if has_atr:
            atr_s = df[['atr']].sort_index().reset_index()
            atr_s.columns = ['_atime', 'atr']

        cal = cal.copy().sort_values('timestamp').reset_index(drop=True)
        ev = cal[['timestamp']].copy()
        ev['window_end'] = ev['timestamp'] + window

        # "before" = last close strictly before the event (allow_exact_matches=False,
        # matching the old code's strict `<` -- an exact-timestamp bar shouldn't
        # count as pre-event baseline, or it could cancel out the very move
        # being measured if a release lands exactly on a bar boundary).
        before = pd.merge_asof(
            ev[['timestamp']], price, left_on='timestamp', right_on='_ptime',
            direction='backward', allow_exact_matches=False
        )['close']

        # "after" = last close at-or-before (event_time + window). Also must
        # itself be strictly after the event -- otherwise nothing updated
        # inside the window at all (e.g. a weekend/holiday gap) and this
        # would just re-find a stale pre-event price, matching the old
        # code's after.empty -> NaN case instead of silently zeroing out
        # the move.
        after_row = pd.merge_asof(
            ev[['window_end']], price, left_on='window_end', right_on='_ptime',
            direction='backward', allow_exact_matches=True
        )
        after, after_time = after_row['close'], after_row['_ptime']

        move = (after - before).abs()
        move = move.where(before.notna() & after.notna() & (after_time > ev['timestamp']))

        if has_atr:
            scale = pd.merge_asof(
                ev[['timestamp']], atr_s, left_on='timestamp', right_on='_atime',
                direction='backward', allow_exact_matches=False
            )['atr']
            safe = scale.notna() & (scale > 0)
            move = pd.Series(np.where(safe, move / scale.replace(0, np.nan), move), index=move.index)

        cal['realized_move'] = move.values
        # Walk-forward: expanding mean of strictly earlier occurrences of the same event name.
        cal['historical_avg_move'] = (
            cal.groupby('event')['realized_move']
            .apply(lambda s: s.shift(1).expanding().mean())
            .reset_index(level=0, drop=True)
        )
        return cal

    def get_relevant_events(self, impact_levels=None):
        """Returns the raw calendar (timestamp, currency, impact, event),
        filtered to this instance's relevant currencies and optionally a
        set of impact levels (e.g. ['high']). For callers that need actual
        event timestamps/identities rather than the derived per-bar cal_*
        features -- e.g. EventDrivenLabeller, which needs to pick a single
        entry bar ahead of each qualifying event."""
        cal = self._load_calendar()
        if impact_levels:
            cal = cal[cal['impact'].isin(impact_levels)]
        return cal

    def export_event_type_stats(self, df, output_path):
        """Writes event_name -> average historical realized move as a small
        JSON lookup table, using ALL available history (not the walk-forward
        restricted version used inside enrich() -- there's no leakage
        concern here since this is exported *for* future/live use, not
        attached to historical training rows).

        A live execution bridge only has whatever bars it just pulled from
        MT5 -- nowhere near enough history to compute this itself. This
        lookup table is what lets it use the same "how big does this event
        type usually move price" prior without recomputing years of history
        on every tick: Zenith just reads this file, refreshed whenever this
        pipeline next processes calendar data.
        """
        cal = self._load_calendar()
        if cal.empty or 'close' not in df.columns:
            return None

        cal = self._add_event_type_history(cal, df)
        # Recompute with the FULL (non-walk-forward-shifted) realized_move,
        # since this export is meant to reflect "everything known as of now".
        stats = cal.dropna(subset=['realized_move']).groupby('event')['realized_move'].mean().to_dict()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=4)

        print(f"    [✔] Event-type stats exported: {len(stats)} event type(s) -> {output_path.name}")
        return output_path

    def enrich(self, df):
        """Adds 5 calendar-derived columns to df (which must have a sorted
        DatetimeIndex) and returns it. Falls back to safe defaults (no known
        events) rather than failing if the calendar has no coverage for this
        symbol's currencies."""
        cal = self._load_calendar()
        cap_minutes = self.lookahead_hours * 60

        if cal.empty:
            print(f"    [!] No calendar events found for currencies {self.relevant_currencies} -- "
                  f"calendar features will be all-default (no events known).")
            df['cal_mins_to_next_event'] = float(cap_minutes)
            df['cal_mins_since_last_event'] = float(cap_minutes)
            df['cal_next_event_impact'] = 0
            df['cal_in_event_window'] = 0
            df['cal_high_impact_count_today'] = 0
            df['cal_next_event_expected_move'] = 0.0
            return df

        cal = self._add_event_type_history(cal, df)
        bars = pd.DataFrame({'time': df.index}).sort_values('time').reset_index(drop=True)

        # Next event: forward merge_asof gives the nearest event AT OR AFTER
        # each bar -- a pure schedule lookup, never an outcome lookup.
        next_ev = pd.merge_asof(bars, cal[['timestamp', 'impact_weight', 'historical_avg_move']],
                                 left_on='time', right_on='timestamp', direction='forward')
        mins_to_next = (next_ev['timestamp'] - next_ev['time']).dt.total_seconds() / 60
        within_horizon = mins_to_next <= cap_minutes
        df['cal_mins_to_next_event'] = mins_to_next.clip(upper=cap_minutes).fillna(cap_minutes).to_numpy()
        df['cal_next_event_impact'] = np.where(
            within_horizon.fillna(False).to_numpy(), next_ev['impact_weight'].fillna(0).to_numpy(), 0
        )
        df['cal_next_event_expected_move'] = np.where(
            within_horizon.fillna(False).to_numpy(), next_ev['historical_avg_move'].fillna(0).to_numpy(), 0.0
        )

        # Last event: backward merge_asof gives the nearest event AT OR BEFORE.
        last_ev = pd.merge_asof(bars, cal[['timestamp']], left_on='time', right_on='timestamp', direction='backward')
        mins_since = (last_ev['time'] - last_ev['timestamp']).dt.total_seconds() / 60
        df['cal_mins_since_last_event'] = mins_since.clip(upper=cap_minutes).fillna(cap_minutes).to_numpy()

        df['cal_in_event_window'] = (
            (df['cal_mins_to_next_event'] <= self.event_window_minutes)
            | (df['cal_mins_since_last_event'] <= self.event_window_minutes)
        ).astype(int)

        # High-impact event count for the bar's own calendar date.
        high_impact = cal[cal['impact'] == 'high'].copy()
        high_impact['date'] = high_impact['timestamp'].dt.date
        counts_by_date = high_impact.groupby('date').size()
        df['cal_high_impact_count_today'] = (
            pd.Series(df.index.date, index=df.index).map(counts_by_date).fillna(0).astype(int)
        )

        print(f"    [✔] Economic calendar features added: 6 columns "
              f"({len(cal)} relevant events for {self.relevant_currencies})")
        return df
