import numpy as np
import pandas as pd
from tqdm import tqdm


class EventDrivenLabeller:
    """
    Builds a news-event-CENTRIC labeled dataset: only the single bar
    immediately preceding each qualifying calendar event becomes a training
    row (every other bar is dropped), and the barrier width driving every
    target is sized off that event's own historical move size
    (cal_next_event_expected_move, already ATR-normalized by
    economic_calendar.py) rather than a fixed multiple. Both WHICH rows get
    trained on and WHAT counts as a win are driven by the calendar, not
    added as one feature among a hundred.

    Produces THREE parallel target columns over the same entry rows and the
    same dynamic barrier, differing only in what counts as a win -- which of
    these actually makes money is an empirical question for Azimuth's
    existing backtest/Sharpe-ratio tooling to answer, not something to
    decide up front here:

    - target_news_breakout    : direction-agnostic. 1 if EITHER barrier is
                                 touched within the post-event horizon (a
                                 volatility-expansion bet -- sound even
                                 though released values are never used,
                                 since it never needs to know direction).
    - target_news_momentum    : observes price direction over a short
                                 window AFTER the event, then labels 1 if
                                 that direction goes on to touch its own
                                 barrier within the remaining horizon, 0 if
                                 it reverses/fails instead. Only uses
                                 information observable after the release,
                                 never the released value itself.
    - target_news_directional : the same 0 (bear win) / 1 (no clear winner)
                                 / 2 (bull win) convention already used by
                                 UltimateLabeller's target_70-95, just
                                 event-gated and using the event-informed
                                 barrier instead of a fixed percentile.

    Only fires for events with a positive cal_next_event_expected_move --
    without a historical prior for that event type there's no principled
    way to size a barrier at all, so it's skipped rather than guessed at.
    """

    def __init__(self, pre_event_window_minutes=15, post_event_horizon_minutes=60,
                 momentum_observation_minutes=5, barrier_multiplier=1.0):
        self.pre_event_window_minutes = pre_event_window_minutes
        self.post_event_horizon_minutes = post_event_horizon_minutes
        self.momentum_observation_minutes = momentum_observation_minutes
        self.barrier_multiplier = barrier_multiplier

    def label(self, df, calendar_events):
        """
        df must already have 'close', 'atr', and 'cal_next_event_expected_move'
        (i.e. this runs AFTER economic_calendar.py's enrich() in Phase 7B).
        calendar_events is a DataFrame with a 'timestamp' column (already
        filtered to whichever currencies/impact levels should qualify --
        the caller decides that, this class only handles the labeling).

        Returns a new DataFrame containing ONLY the qualifying entry rows,
        each carrying the three target columns above plus 'news_event_time'
        (which specific event this row is entered ahead of, for traceability).
        """
        required = {'close', 'atr', 'cal_next_event_expected_move'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"[EventDrivenLabeller] Missing required column(s): {missing}. "
                f"Run economic_calendar.py's enrich() before this."
            )

        df = df.sort_index()
        price = df['close']
        pre_window = pd.Timedelta(minutes=self.pre_event_window_minutes)
        horizon = pd.Timedelta(minutes=self.post_event_horizon_minutes)
        observe = pd.Timedelta(minutes=self.momentum_observation_minutes)

        entry_rows = []
        event_times = pd.to_datetime(calendar_events['timestamp']).sort_values()
        for event_time in tqdm(event_times, desc="    [News Labeller] Event-gating bars",
                                unit="event", leave=False):
            candidates = df.loc[(df.index <= event_time) & (df.index > event_time - pre_window)]
            if candidates.empty:
                continue
            entry_ts = candidates.index[-1]
            entry_bar = df.loc[entry_ts]

            expected_move = entry_bar['cal_next_event_expected_move']
            atr = entry_bar['atr']
            if not (expected_move > 0) or not (atr > 0):
                continue

            entry_price = entry_bar['close']
            barrier_width = expected_move * atr * self.barrier_multiplier

            window = price.loc[(price.index > event_time) & (price.index <= event_time + horizon)]
            if window.empty:
                continue

            up_touch = (window - entry_price) >= barrier_width
            down_touch = (entry_price - window) >= barrier_width
            hit_up, hit_down = bool(up_touch.any()), bool(down_touch.any())

            if hit_up and not hit_down:
                directional = 2
            elif hit_down and not hit_up:
                directional = 0
            else:
                directional = 1  # neither touched, or both (conflict) -- no clear winner

            breakout = int(hit_up or hit_down)

            obs_window = price.loc[(price.index > event_time) & (price.index <= event_time + observe)]
            momentum = np.nan
            if not obs_window.empty:
                remaining = price.loc[(price.index > event_time + observe) & (price.index <= event_time + horizon)]
                if not remaining.empty:
                    established_up = obs_window.iloc[-1] >= entry_price
                    if established_up:
                        momentum = int(((remaining - entry_price) >= barrier_width).any())
                    else:
                        momentum = int(((entry_price - remaining) >= barrier_width).any())

            # df arrives already carrying the continuous dataset's own target_70-95
            # (and target_agnostic/target_return, if generated) from UltimateLabeller's
            # earlier pass over the SAME interim file -- those describe what happens
            # over the next few bars in ordinary continuous trading, not around this
            # news event, and must not leak into a news-driven row under their old
            # names next to the new targets below.
            row = entry_bar.drop(labels=[c for c in entry_bar.index if 'target' in c.lower()]).copy()
            row['news_event_time'] = event_time
            row['target_news_breakout'] = breakout
            row['target_news_directional'] = directional
            row['target_news_momentum'] = momentum
            entry_rows.append(row)

        if not entry_rows:
            non_target_cols = [c for c in df.columns if 'target' not in c.lower()]
            return pd.DataFrame(columns=non_target_cols + [
                'news_event_time', 'target_news_breakout', 'target_news_directional', 'target_news_momentum'
            ])

        result = pd.DataFrame(entry_rows)
        result.index.name = 'time'  # building from a list of Series drops this otherwise --
        # every other dataset in this pipeline names its timestamp index/column 'time'
        # Two events can occasionally share the same entry bar (rare, back-to-back
        # releases) -- keep the later event since it's the more imminent catalyst
        # for that bar.
        result = result[~result.index.duplicated(keep='last')]
        return result.dropna(subset=['target_news_momentum'])
