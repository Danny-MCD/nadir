# Economic Calendar Data

`economic_calendar.py` reads a CSV from this folder to build calendar-aware features
(time to next/last high-impact event, whether a bar sits inside an event window,
how many high-impact events land on the bar's calendar day, and a historical
"how big does this event type usually move price" prior). It only ever uses
**event timing and impact level** -- never the released value -- since timing is
scheduled and public well in advance, the same principle already used by the
existing `sess_mins_to_london` / `sess_mins_to_ny` session features.

## Files in this folder

- **`example_calendar.csv`** -- a schema template only, a handful of illustrative
  rows so you can see the exact format expected. Not a verified historical record.
- **`example_holidays.csv`** -- a sample holiday list for the Holiday module.
- **`event_history.csv`** -- the real, working calendar the pipeline reads by
  default. **Optional, and built by you** -- see "Building the calendar" below.
  It isn't shipped with the code: it's derived from Forex Factory's calendar,
  which can't be redistributed.
- **`event_type_stats.json`** -- auto-generated. A small `event name -> average
  historical move size` lookup, exported by `economic_calendar.py` every time it
  runs, and read live by Zenith (see "Using this live" below).

## Required schema

```
timestamp,currency,impact,event
2024-01-05 13:30:00,USD,high,Non-Farm Payrolls
2024-01-31 19:00:00,USD,high,FOMC Rate Decision
2024-02-13 13:30:00,USD,high,CPI y/y
```

- `timestamp` -- ISO-parseable datetime, in **GMT**, matching every other timestamp
  in this pipeline.
- `currency` -- 3-letter ISO currency code (`USD`, `EUR`, `GBP`, `JPY`, `AUD`, ...).
  `EconomicCalendarFeatures` automatically filters to whichever currencies the
  target symbol is actually exposed to (e.g. EURUSD only looks at EUR and USD rows),
  so one calendar file can cover every symbol you track.
- `impact` -- `high`, `medium`, or `low`.
- `event` -- the event's name (e.g. "Non-Farm Payrolls"). This is what the
  historical-move feature groups by, so keep naming consistent across
  occurrences of the same recurring event.

## Building the calendar (optional)

You only need this if you want the **Economic Calendar** enrichment module (#1).
Every other part of NADIR works without it.

```
python scripts/rebuild_calendar.py            # build, validate, then swap in
python scripts/rebuild_calendar.py --dry-run  # build and validate only
```

Takes roughly **5-10 minutes**. No signup, no API key. You can also let NADIR
do it for you: if you pick module #1 and there's no full calendar yet, the
orchestrator asks whether to build it now or skip the module (skip is the
default). For scripted runs, `build_dataset_noninteractive.py --build-calendar`
does the same; without that flag the module is skipped with a message.

It combines three free sources (`calendar_builder.py`):

1. **History, 2007-01-01 to 2025-04-07** -- a community archive of Forex
   Factory's calendar ([Ehsanrs2/Forex_Factory_Calendar](https://huggingface.co/datasets/Ehsanrs2/Forex_Factory_Calendar)
   on Hugging Face, ~65 MB), via `historical_calendar_import.py`. The archive's
   times need repairing: ~30% of rows carry a placeholder 00:00 time (Forex
   Factory only prints a time on the first event of each time slot), and its
   2023-24 summer rows carry a stale Iran DST offset (+04:30 instead of
   +03:30). Placeholder times are recovered from the real times shown that day
   plus each event's usual local release time; rows that can't be placed
   confidently are dropped, not guessed.
2. **April 2025 to today** -- Forex Factory's calendar pages, one request per
   week, ~2 s apart (`calendar_gap_fill.py`). Events sharing a time slot inherit
   the slot's time.
3. **This week** -- Forex Factory's public weekly feed (`calendar_fetcher.py`;
   its times are UTC).

The result is then **validated** against release times known independently of
the data, and only replaces the existing file (keeping a dated `.bak`) if every
check passes:

- US Non-Farm Payrolls at 08:30 New York, on a Friday, every month
- US CPI m/m and weekly jobless claims at 08:30 New York (claims checked year by year)
- EUR/GBP releases essentially never before 05:00 UTC
- every month covered, no duplicates

## Keeping it current

When you select the Economic Calendar module, the orchestrator also asks
whether to refresh from the weekly feed first -- say **y** and it appends this
week's events (deduplicated). Run it at least every few weeks; if you fall
further behind, just run `scripts/rebuild_calendar.py` again.

Every commercial economic-calendar API checked before landing on this (Finnhub,
EOD Historical Data, Trading Economics, Financial Modeling Prep) gates the
calendar specifically behind a paid plan -- Forex Factory's public feed is the
one genuinely free exception.

## A strategy built AROUND news events: `event_driven_labeller.py`

Everything above makes calendar data *available* to a model as a handful of
extra columns among a hundred others -- whatever weight it gets is whatever
the model organically decides. `event_driven_labeller.py` is different: it
makes news events the model's *only* context, by changing which rows even
get trained on, not just what features they carry.

Wired into `nadir_orchestrator.py`'s Phase 7C (only appears if the Economic
Calendar module was selected in Phase 6B). When you say yes:

1. **Only bars immediately before a qualifying event become training rows.**
   Every other bar is dropped entirely -- a model trained on this dataset has
   no generic market behavior to fall back on, only event context.
2. **Barrier width is sized off that specific event's own historical move
   size** (`cal_next_event_expected_move`, already ATR-normalized), not a
   fixed multiple -- an NFP-sized barrier for NFP, a smaller one for a
   routine speech.
3. **Three target columns get produced on the same rows**, since released
   values are never used (no leakage) so direction can't be known in
   advance -- which of these three actually makes money is an empirical
   question for Azimuth's existing backtest/Sharpe-ratio tools to answer,
   not something to guess correctly up front:
   - `target_news_breakout` -- direction-agnostic: did price move far enough
     in *either* direction (a volatility-expansion bet)?
   - `target_news_momentum` -- observes which way price moves in the first
     few minutes after the release, then bets that direction continues.
   - `target_news_directional` -- the same 0/1/2 (bear/no-winner/bull)
     convention as `target_70`-`target_95`, just event-gated with the
     event-informed barrier instead of a fixed percentile.

Produces a **separate dataset file** (`..._NEWS.csv`, alongside the normal
continuous dataset in `training_ready/`) since the row-selection is
fundamentally different from the continuous bar-by-bar datasets -- synced to
both Nadir's and Azimuth's `training_ready/` the same way as the main
dataset. In Azimuth, just pick one of the three `target_news_*` columns as
`chosen_target` like any other target, train, and compare backtest results
across all three to see which strategy the data actually supports.

## The historical event-type feature (`cal_next_event_expected_move`)

For each upcoming event, this looks up how big price has historically moved in
the `event_move_window_minutes` (default 60) after *past* occurrences of that
same event name -- a magnitude prior ("NFP-type events have historically moved
this pair by about 1.5x ATR"), computed walk-forward (only ever using
occurrences strictly before the one being labeled) so it never touches the
current occurrence's outcome.

Every time `economic_calendar.py` runs, it also exports the **current, full-history**
version of this lookup to `event_type_stats.json` -- this is what makes the
feature usable live (see below).

## Using this live, in Zenith

A live execution bridge only has whatever bars it just pulled from MT5 (a few
hundred to a thousand) -- nowhere near enough history to compute "how did price
move after the last 20 NFPs" itself. So the live and training-time
implementations split the work differently:

- **Timing/impact features** (`cal_mins_to_next_event`, `cal_next_event_impact`,
  `cal_mins_since_last_event`, `cal_in_event_window`, `cal_high_impact_count_today`)
  only need the calendar's own timestamps, so Zenith's `live_calendar_features.py`
  recomputes them fresh every cycle, identically to training.
- **`cal_next_event_expected_move`** is looked up from `event_type_stats.json`
  instead of recomputed -- the same prior, just refreshed on NADIR's schedule
  (whenever you next run the pipeline / refresh the calendar) rather than live.

For this to work, Zenith needs read access to both files. `mt5_bridge.py`
defaults to the sibling-repo path (`../The-DAI-NADIR/data/calendar/...`), asked
at startup with an option to skip entirely if a given model wasn't trained with
calendar features. If Nadir and Zenith ever run on different machines, keep
`event_history.csv` and `event_type_stats.json` synced between them the same way
`training_ready/` already is (OneDrive, or a manual copy) -- they're small files,
this is not the export-heavy part of the pipeline.
