# Alt-Data: Events vs. Commodity Price

> **Research notes, not advice.** Any returns, win rates or other results
> quoted in this document are hypothetical backtests on historical data. They
> are not a forecast or a guarantee, ignore many real-world trading costs and
> conditions, and past results don't predict future ones. Nothing here is
> financial or investment advice.
>
> **The data files aren't included.** Generate them yourself with
> `python python/src/data_manager/alt_data/run_alt_data_refresh.py`
> (free sources, no key needed except EIA). Each source has its own terms of
> use -- check them before republishing anything you generate.

Free, automatically-refreshed alternative-data sources, each joined against
daily commodity closes so the pattern between a real-world event and what
the price actually did afterward is a spreadsheet away, not a research
project. Built to extend the same "scheduled release, tradeable surprise"
logic used by a news-straddle strategy on FX, beyond
price-derived indicators into three genuinely different information
channels: natural disasters, geopolitical conflict, and weather.

These three were picked from a wider survey of 13 alternative-data
categories as the ones worth building first.

## Everything here is free, no API key, no signup wall

| Source | Category | Access |
|---|---|---|
| USGS Earthquake API | Natural disasters | Free, no key |
| NOAA HURDAT2 (via NHC) | Natural disasters (hurricanes) | Free, no key |
| GDELT 2.0 Event Database | Geopolitical/conflict | Free, no key |
| Open-Meteo Historical Archive | Weather | Free, no key (non-commercial rate limits) |
| FRED (DCOILWTICO) | CrudeOIL price reference | Free, no key |
| DAI-DataLibrary (OneDrive) | GOLD price reference | Already existed, M1 resampled to daily here |
| MT5 live API (your broker) | ENEL_IT/RWE_DE/ENGIE_FR/ENI_IT/BP_UK/EUROPE_50/FRANCE_40 price reference | Broker's own history, free (already-open account) -- see European weather->energy section below for why |

## Files in this folder

- **`disaster_events.csv`** -- raw USGS earthquakes (M>=5.5) + NOAA hurricane
  best-track points (HURDAT2), populated/grown by `disaster_fetcher.py`.
- **`geopolitical_events.csv`** -- GDELT conflict events (QuadClass 4 =
  "Material Conflict") involving an oil-relevant country, with >=15 media
  mentions, populated/grown by `geopolitical_fetcher.py`.
- **`weather_events.csv`** -- days where a Gulf Coast/Permian Basin region's
  max temperature deviated >=8C from its own climatological normal for
  that calendar day ("unusually hot/cold"), populated by `weather_fetcher.py`.
- **`europe_weather_events.csv`** -- days where Ireland/UK/Germany temperature,
  wind speed, OR solar radiation deviated >=2 standard deviations from its
  own climatological normal (plus a precomputed `is_cold_and_calm` compound
  flag), populated by `europe_weather_fetcher.py`. See "European weather ->
  energy" below.
- **`correlated/`** -- the actual deliverable: each event file joined
  against GOLD and CrudeOIL daily closes, with the 1/3/5-trading-day price
  move after the event attached as columns. This is what an ML pipeline
  or a human eyeballing a pattern should actually open.
  - `disasters_vs_price.csv`, `weather_vs_price.csv` -- one row per event,
    already a manageable size (hundreds/low thousands of rows).
  - `geopolitical_vs_price.csv` -- one row per individual filtered GDELT
    event (170,000+ rows) -- kept for provenance/drill-down, not really
    meant for eyeballing.
  - `geopolitical_daily_vs_price.csv` -- **the one to actually look at**:
    GDELT collapsed to one row per DAY (conflict event count, most-severe
    Goldstein score, total media mentions, countries involved that day),
    joined against price. A conflict-intensity index vs. what the
    commodity did next, not a wall of individual skirmish mentions.
- **`logs/`** -- output from each scheduled run, one file per run, for
  diagnosing a failed unattended refresh without re-running it live.

## Schema: `correlated/*.csv`

Every row is one historical event plus, for each commodity (`GOLD`,
`CRUDEOIL`):

```
<COMMODITY>_close_before   -- the commodity's close on/before the event date
<COMMODITY>_move_1d_pct    -- % change from close_before to 1 trading day later
<COMMODITY>_move_3d_pct    -- ...3 trading days later
<COMMODITY>_move_5d_pct    -- ...5 trading days later
```

alongside whatever columns describe the event itself (magnitude/category
for disasters, actor countries and Goldstein conflict-intensity score for
geopolitical events, temperature anomaly for weather). A `None`/empty move
value means the event fell outside the commodity's available price history
(e.g. a 1990s earthquake correlated against GOLD, whose local history only
starts in 2016) or too close to the end of the series for a full forward
window -- not a data error.

## Keeping this current

`run_alt_data_refresh.py` re-runs all three fetchers (each incremental --
resumes from whatever's already on disk, same append+dedup contract as
`calendar_fetcher.py`) and rebuilds every `correlated/*.csv`. A Windows
Task Scheduler job (`NADIR_AltData_DailyRefresh`, registered via
`register_alt_data_task.ps1` at the repo root) runs this daily at 06:00
local time, unattended -- re-run `register_alt_data_task.ps1` after pulling
repo changes on a new machine to set it up there too (it's per-machine,
like the OneDrive library path in `.nadir_local_config.json`).

To run it by hand instead of waiting for the schedule:

```powershell
.\run_alt_data_refresh.ps1
```

## Pattern scan + backtest (`pattern_scanner.py`, `event_pattern_backtest.py`)

Two follow-on scripts that turn the correlated spreadsheets into an actual
answer to "is any of this worth trading":

- **`pattern_scanner.py`** screens ~170 candidate event filters (magnitude/
  category/anomaly-size/conflict-intensity thresholds x commodity x
  1/3/5-day window) and ranks them by **excess t-stat vs. the commodity's
  own unconditional baseline move** over the same window -- not raw mean,
  specifically so a candidate doesn't get credit for just riding GOLD's
  2016-2025 bull market or CrudeOIL's own drift. Candidates below a 15-
  sample floor are dropped before ranking, not just down-weighted -- a
  3-event "pattern" is a story, not a signal. Output:
  `correlated/pattern_scan_ranked.csv`.
- **`event_pattern_backtest.py`** takes 5 diversified survivors (spanning
  all 3 sources, both commodities, both long and short) and simulates an
  actual account: ONE position at a time per pattern (a new signal is
  skipped while a prior trade from the same pattern is still open, so
  trade counts here are well below the scanner's raw sample sizes -- that's
  intentional, not a bug), a flat round-trip cost assumption, fixed
  fractional position sizing (25% of equity, since none of these carry a
  stop-loss), and a buy-and-hold benchmark over the identical period +
  a first-half-vs-second-half consistency check. Output:
  `correlated/event_pattern_backtest_summary.csv` and `..._trades.csv`.

**Result, 2026-08-07**: of the 5 backtested, only one both beat its
buy-and-hold benchmark AND got stronger (not weaker) from the first half
of its trade sequence to the second -- **high-volume geopolitical conflict
days (event count >= 85th percentile) -> long CrudeOIL, 5-day hold**:
+17.65% vs. buy-and-hold's +15.33%, at a fraction of the drawdown (5.90%
vs. 39.26%), with the edge growing from +0.82%/trade in the first half to
+2.98%/trade in the second. The other 4 were real, statistically-screened
patterns that still lost to simply holding the asset once realistic costs
and a proper benchmark were applied -- most notably the earthquake->GOLD
pattern, whose apparent statistical significance (t=6.36 raw, driven by a
huge n=1285 sample) shrank to a barely-there +0.056%/trade net edge once
actually simulated as trades, confirming that passing a significance
screen and being a WORTHWHILE strategy are two different bars.

## European weather -> energy (2026-08-17): clean null result

Phase 1 of a proposed "weather market radar" project (full write-up in
project memory) -- the hypothesis: does Ireland/UK/Germany weather
(temperature -> demand, wind -> generation, solar -> generation,
especially the compound "cold + calm" case) predict moves in a REAL,
tradeable European energy proxy. Deliberately built against
**tradeable instruments the user's own broker actually offers** (not an
abstract wholesale price like ENTSO-E's day-ahead electricity, which
isn't itself something a retail account can trade) -- `europe_weather_fetcher.py`
computes a z-score anomaly (not a fixed-degrees threshold, since temp/
wind/solar are different units) for 4 regions (Dublin, London, Hull,
Hamburg) against 7 live-MT5-sourced European energy/utility candidates
found via a broad broker symbol sweep: `ENEL_IT`, `RWE_DE`, `ENGIE_FR`
(real generation/gas utilities, not just an index), `ENI_IT`, `BP_UK`
(oil/gas majors with European gas exposure), `EUROPE_50`, `FRANCE_40`
(broad index controls). `GOLD` stays in the comparison as the existing
"should show nothing" control.

**Scanner stage**: 1,320 candidates screened. Several of the top-ranked
(excess t-stat 12-16) were on n=19 samples -- a classic small-sample
artifact (1-2 outlier events dominating the mean), explicitly excluded
from backtesting rather than treated as credible just because the
number looked big. The real-sample survivors (n=184-554): wind extremes
-> `ENEL_IT`, temperature extremes -> `BP_UK`/`ENI_IT`/`ENEL_IT`.

**Backtest stage**: none of the 4 backtested candidates beat their
buy-and-hold benchmark (all 4 heavily-appreciating European
utility/energy stocks over this window made 60-170% just held
throughout, which a low-frequency 1-5 day event strategy can't
realistically outrun even with a real short-term edge -- a genuinely
harsh bar, not just this pattern's fault). More decisively, 2 of the 4
FAILED the first-half-vs-second-half consistency check outright (sign
flip: wind->ENEL_IT went from +0.70%/trade to -0.05%/trade; temp-low->
ENEL_IT flipped from +0.03% to -0.004%, essentially zero both halves).
The other 2 kept the same sign but decayed sharply (temp-high->BP_UK:
+1.72%/trade first half -> +0.35% second half).

**The user's own specific "cold + calm" hypothesis was checked
directly** (54 compound candidates scanned): it does NOT show up on the
relevant utility stocks. `ENGIE_FR` actually moves in the OPPOSITE
direction from the theory on cold+calm days (excess t-stat -3.39,
n=45) -- if anything mildly contradicting the "higher prices help the
generator" mechanism, not confirming it. `ENEL_IT`/`RWE_DE` show no
signal at all (t near zero). The one modestly-significant compound-case
hit was on `CRUDEOIL` (t=3.51, n=52) -- not a European instrument, and
a different (if plausible on its own) mechanism than what this was
testing for.

**Bottom line**: same shape as most alt-data hypotheses tested in this
project (weather->CrudeOIL Gulf/Permian being the one exception that
DID survive its own backtest) -- a real, honestly-screened idea that
didn't clear the bar this time, with these specific instruments/
thresholds/regions. Not backed into Phase 2 (an operational daily
signal system + paper trading + website) on this evidence, per the
explicit gate the project plan set for this work. Revisiting with
different thresholds, additional regions, or a genuinely different
instrument (e.g. testing whether the effect is cleaner on a pure-play
wind generator rather than a diversified utility) is a reasonable next
step if this gets picked up again -- this result rules out the specific
candidates tested, not the underlying idea.

## European weather -> energy, sustained/cumulative follow-up (2026-08-17, same day)

User pushback on the clean-null result above: "maybe the pattern is more
subtle over days not smaller timeframes" -- and separately, an important
conceptual point that this project should keep designing toward: the
system should recognize CUMULATIVE PRESSURE building (across weather now,
other factors later), not just react to a single day's spike. Both are
right, and testable: `europe_weather_fetcher.fetch_and_update_sustained()`
redefines the trigger as a 5-day ROLLING MEAN z-score clearing a lower
(1.0 std dev) threshold, collapsed to one row per continuous SPELL (at
its start date, since that's the earliest point a real decision could
be made) -- same "don't let overlapping readings of one event inflate
the sample" reasoning as the hurricane-peak collapse elsewhere in this
pipeline. 1,719 real spells found, 83 of them the compound sustained
cold+calm case.

**Result: a real, meaningfully improved (not yet proven) finding.**
Unlike the single-day version, ALL 4 backtested sustained candidates
kept the SAME SIGN across the first and second half of their trade
history (0 of 4 flipped, vs. 2 of 4 for the single-day version). The
best candidate, "sustained hot spell -> LONG ENEL_IT, 5d hold" (127
trades), held a stable ~60% win rate across both halves and produced
the best absolute account return (+30.80%) of anything tested in this
whole investigation. The user's own cold+calm hypothesis now shows a
real, consistent, decent-sample (n=33 trades) positive effect -- just on
the broad indices (EUROPE_50/FRANCE_40) rather than the individual
utility stocks tested for the single-day version.

**None beat buy-and-hold** -- but that bar is arguably unfair for this
specific case: ENEL_IT/EUROPE_50/FRANCE_40 each returned 97-164% simply
HELD over this window, which a strategy only in the market for 5-day
event windows structurally cannot outrun regardless of whether its
entry timing is genuinely good. The win-rate stability and consistent
sign across both halves are more direct evidence of a real (if modest)
effect than the buy-and-hold comparison here. Not yet strong enough to
call this a proven, tradeable edge -- but a real step up from the
single-day version's clean null, worth further work (a risk-adjusted
comparison rather than raw buy-and-hold, and/or the forecast-surprise
angle below) rather than abandoning the idea.

## European weather -> energy, forecast-surprise follow-up (2026-08-17, same day)

The genuinely-correct version of the original idea: react to a FORECAST
REVISION, not realized weather -- "ECMWF shifted its forecast
dramatically colder, but the market hasn't moved yet." Feasibility was
checked empirically before building anything (see commit history): Open-
Meteo's free [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api)
archives what a model forecast for a given day at different lead times.
Real (non-null) data was confirmed to start ~April 2024 by probing
several dates live -- meaningfully shorter than the 10-year window the
other two tests used (~2.3 years vs. 10), a real constraint on sample
size, not a footnote.

`europe_weather_forecast_surprise_fetcher.py` computes `revision =
(1-day-out forecast) - (5-day-out forecast)` for the same target day,
standardized to a z-score, and -- critically -- timestamps each event to
when the 1-day-out forecast was actually ISSUED (target date minus 1
day), not to when the weather happened. This is what makes it a
genuinely actionable, ahead-of-the-event test rather than a repeat of
the realized-weather one. 602 real events found, 49 the compound
"forecast turned colder+calmer" case.

**Result: weaker than the sustained/cumulative version, a real if
modestly disappointing finding.** The strongest-sample candidate ("wind
forecast turned lower -> BP_UK", n=70 trades) came back at essentially
a coin-flip win rate (51.4%) with the first half of its trade sequence
showing almost no edge at all (+0.01%/trade) before the second half
picked up -- not a stable, present-throughout effect. The compound
colder+calmer case on GOLD (n=22, smaller sample) was the most
consistent of this batch (68%/64% win rate across both halves), but on
a small sample and on GOLD rather than a European instrument directly.
Plausible reasons, stated as reasoning not certainty: the shorter 2.3-
year window gives real effects less room to show up statistically; or
markets may simply price forecast revisions efficiently enough within a
few days that little exploitable edge survives to be captured this way;
or the specific 1-day-vs-5-day lead-time comparison chosen here isn't
the right pair (untried: other lead-time combinations).

## Phase 1 overall verdict, across all three framings tested today

| Framing | Best result | Verdict |
|---|---|---|
| Single-day realized weather | 0/4 candidates beat buy-and-hold, 2/4 flipped sign between halves | Clean null |
| Sustained/cumulative (multi-day spell) | 4/4 kept consistent sign; best candidate +30.80% absolute return, stable ~60% win rate both halves | Real, most promising of the three -- not yet proven |
| Forecast-surprise (revision, not realized) | Mostly near-coin-flip; one small-sample exception on GOLD | Weaker than expected for the theoretically "more correct" version |

None of the three cleared this project's full bar (beats buy-and-hold
AND consistent across both halves) well enough to justify starting
Phase 2 (the separate operational repo + paper trading + website) on
this evidence. The sustained/cumulative angle is the one worth
returning to first if this gets picked up again -- a risk-adjusted
benchmark (rather than raw buy-and-hold, which penalizes any low-
frequency strategy against these specific stocks' exceptional multi-
year rallies) is the natural next diagnostic before either committing
further or setting the idea aside.

## Risk-adjusted re-check of Phase 1's sustained/cumulative candidates (2026-08-17, same day)

The Phase 1 verdict above named "raw buy-and-hold" as a potentially unfair
benchmark for a 5-day event strategy competing against stocks that
rallied 96-227% just sitting there over the same window -- flagged as the
natural next diagnostic. Added `strategy_return_per_dd` / `buy_and_hold_
return_per_dd` (return / max drawdown, a Calmar-style measure) to
`event_pattern_backtest.py`'s summary and re-ran every pattern in this
project through it.

**This changes the picture materially for the sustained/cumulative
candidates specifically**: every one of them LOSES on raw return but WINS
on a risk-adjusted basis --

| Pattern | Raw: beats B&H? | Risk-adjusted: strategy vs. B&H | Beats risk-adjusted? |
|---|---|---|---|
| Sustained hot spell -> ENEL_IT, 5d | No (30.80% vs 163.58%) | 7.700 vs 2.961 | **Yes** |
| SUSTAINED COMPOUND cold+calm -> EUROPE_50, 5d | No (9.40% vs 103.62%) | 7.581 vs 2.596 | **Yes** |
| SUSTAINED COMPOUND cold+calm -> FRANCE_40, 5d | No (9.38% vs 96.80%) | 8.450 vs 2.478 | **Yes** |
| Temp high z>=2.0 -> BP_UK, 5d | No (24.30% vs 60.67%) | 3.833 vs 0.936 | **Yes** |

The already-live geopolitical pattern (conflict volume -> CrudeOIL) also
confirms real on this measure (2.992 vs 0.390), reinforcing confidence in
the one existing live EA. A stricter follow-up on the single highest-win-
rate sustained candidate (London_UK only, spell>=3 days, not "any
region") was also tested: n=15 signals / 11 trades is genuinely too small
to call a finding on its own, but it kept a 90.9% win rate and consistent
sign both halves (80%/100% win rate) -- a real curiosity worth more data,
not yet a result.

**Honest reading**: this doesn't retroactively make the sustained/
cumulative pattern "proven" -- max drawdown from a handful of trades is a
noisy risk estimate, and "loses on raw return, wins on risk-adjusted
return" is exactly the kind of result that needs to be stated with both
numbers, not just the flattering one. But it does mean the earlier
"promising, not proven" verdict undersold this angle: per unit of pain
taken, this is the best-looking pattern in the whole alt-data project so
far, better than the already-live geopolitical->CrudeOIL EA's own
risk-adjusted ratio. Worth prioritizing over new-idea generation if this
gets picked up again.

## Geopolitical-shape extension (2026-08-17): does conflict->CrudeOIL generalize?

The "is there a niche" review asked whether the ONE proven pattern
(conflict volume/severity -> CrudeOIL, the live EA) generalizes to
instruments with a more DIRECT economic link to conflict than gold/oil:
safe-haven currencies, European defense contractors, freight/logistics.
Checked live for real history depth first (`commodity_prices.py`'s new
loaders) -- General Dynamics (`#GD`) was found and EXCLUDED, only 18
daily bars of history on this broker. BAE Systems (`_BAESYSTEMS.UK`) and
Rheinmetall (`_RHEINMETALL.DE`) both had real, dense coverage from
2025-03 -- and are arguably a BETTER fit anyway (major NATO/European arms
manufacturers with direct conflict-spending exposure, not a diversified
US industrial conglomerate). Expeditors International (`#EXPD`) was the
closest available freight/logistics proxy (no direct shipping-line CFD
like Maersk on this broker). USDCHF/USDJPY added for the safe-haven leg.

| Pattern | Trades | Win rate | Raw vs B&H | Risk-adj vs B&H | Consistent both halves? |
|---|---|---|---|---|---|
| Severe conflict (Goldstein<=-10) -> EXPEDITORS, 5d | 127 | 49.6% | **Loses** (-6.87% vs 290.31%) | Loses (-0.516 vs 8.053) | **No, sign flips** |
| High-volume conflict (p75) -> BAE_SYSTEMS, 3d | 50 | 48.0% | Loses (6.40% vs 26.34%) | **Wins** (1.451 vs 1.176) | Yes |
| High-volume conflict (p75) -> RHEINMETALL_DE, 1d | 160 | 51.9% | **Wins** (11.14% vs -12.59%) | **Wins** (1.396 vs -0.239) | **No, sign flips** |
| High-volume conflict (p90) -> USDJPY, 5d | 28 | 39.3% | Loses (0.72% vs 0.95%, both ~flat) | Barely wins (0.699 vs 0.095) | No |

**Honest reading, per instrument**:
- **EXPEDITORS is a real failure, not a null** -- the pattern scanner's
  screening step actually liked it (n=737, excess t-stat 4.02, the
  strongest sample size of anything in this extension), but the
  position-simulated backtest lost money. The likely cause: EXPEDITORS
  carries by far the widest measured spread of any instrument tested in
  this whole project (0.42% raw, 0.55% padded) -- the same "real signal,
  spread eats it" shape found repeatedly elsewhere (DXY/gold, triangular
  correlation), just discovered here for the first time on an equity
  rather than an FX cross.
- **RHEINMETALL_DE is genuinely interesting but doesn't clear this
  project's bar** -- it's one of the very few patterns anywhere in this
  project's history to beat raw buy-and-hold outright (partly because
  RHEINMETALL_DE itself fell over the test window, an easy benchmark to
  beat), but the edge's sign flips between the first and second half of
  the trade sequence, which is exactly the kind of result the half-split
  check exists to catch. Not backtested long enough yet (only ~17 months
  of RHEINMETALL_DE history on this broker) to be confident either way.
- **BAE_SYSTEMS is a small, real, risk-adjusted-only edge** -- consistent
  both halves, but modest and doesn't beat raw buy-and-hold.
  BAE_SYSTEMS' own price history on this broker stops at 2026-04-30 (a
  real gap, not a bug -- the feed just doesn't extend further), so this
  result is missing the most recent ~3.5 months either way.
- **USDJPY is a clean null** -- and notably, where there WAS a hint of an
  effect, USDJPY rose (dollar strengthened vs. yen) on conflict spikes,
  the OPPOSITE of the textbook "yen is the safe haven" story. Worth
  recording as a real finding against the simple theory, not just a
  non-result. USDCHF was scanned too and cleared no meaningful threshold
  at all (best excess t-stat 1.85) -- excluded from backtesting entirely,
  a clean null for the CHF leg.

## Central bank rate-decision catalyst (2026-08-17)

The originally-intended version of this idea was a genuine forecast-vs-
actual "rate SURPRISE," matching the shape that worked best in the
weather investigation. Blocked: this project's only calendar source
(Forex Factory's free feed, see `calendar_fetcher.py`) deliberately never
reads its own actual/forecast fields and only covers the current week --
no free historical consensus-forecast series was found. Adapted to a
magnitude-of-CHANGE version instead (see `central_bank_rate_fetcher.py`):
FRED's own daily Fed funds target (`DFEDTARU`) and ECB deposit rate
(`ECBDFR`) series, both free/keyless/authoritative, treating any day the
value changes as the decision event. A BOE/GBP equivalent was looked for
and not found as a clean step-function series on FRED -- left out rather
than forced with a noisy proxy. 93 real decisions found (31 Fed, 62 ECB).

| Pattern | Trades | Win rate | Raw vs B&H | Risk-adj vs B&H | Consistent? |
|---|---|---|---|---|---|
| Rate CUT >=0.25pt (any currency) -> GOLD, 1d (n=16, small sample) | 16 | 87.5% | Loses (2.92% vs 136.13%) | **Wins big** (13.905 vs 6.370) | Yes |
| Rate HIKE >=0.25pt (any currency) -> USDCHF, 1d | 33 | 69.7% | **Wins** (1.60% vs -10.16%) | **Wins** (3.333 vs -0.392) | Yes |

**USDCHF on rate hikes is the cleanest single result of this whole
extension round**: beats buy-and-hold on BOTH raw and risk-adjusted
terms, with a real sample size (33 trades, above the 15-trade floor) and
consistent sign in both halves (62.5%/76.5% win rate). Still genuinely
modest in absolute terms (+1.60% strategy return over the test window)
and this is a magnitude-of-change signal, not a true surprise signal --
a real forecast-surprise version (if a free consensus-forecast source is
ever found) would be a natural, higher-priority follow-up on this
specific currency/decision combination. The GOLD/rate-cut result is
eye-catching on risk-adjusted terms but n=16 is right at this project's
sample-size floor -- treated as a lead, not a finding, same caution
applied to every other tiny-sample candidate in this project.

## Other catalyst lines checked and NOT built (2026-08-17)

- **EU gas storage surprises (AGSI+/ENTSO-E)**: genuinely the strongest
  remaining idea in this space, but both free providers checked require
  a real registered API key (confirmed live -- AGSI+ returned "Invalid or
  missing API key" even for an unauthenticated read), not an instant/
  keyless call like everything else in this pipeline. Not built this
  round; a real next step if the user registers for a free key (same
  "built later once credentials exist" pattern as Resale Scout's
  Discogs/eBay collectors).
- **Rhine river-level (barge/logistics constraint on European energy)**:
  a genuinely free, keyless, live API exists (Germany's WSV PEGELONLINE,
  `pegelonline.wsv.de`, confirmed working against the Kaub gauge -- the
  critical chokepoint for Rhine barge traffic). But its REST API only
  ever returns a rolling ~30-day window of measurements regardless of
  the requested range (confirmed live: a 400-day request returned the
  same 30 days as a 30-day request) -- there's no historical archive
  behind this specific endpoint, so it can't be backtested against years
  of price history the way everything else here has been. Live-forward
  monitoring only, not validated -- would need a different (likely non-
  API, portal-scraped) source for real historical depth.

## Candlestick pattern backtest (2026-08-18): does DAI_Candlesticks.mq5's weighting hold up?

Direct follow-up to the ZENITH indicator upgrade (v1.01: pattern weights,
S/R-proximity boost, net pressure gauge) -- built to answer the question
honestly rather than assume the textbook conventions the weights were
based on are correct. `candlestick_pattern_backtest.py` replicates the
indicator's own pattern-shape thresholds exactly (same Doji/Hammer/
Marubozu/Pin-Bar fractions, same 5-bar fractal S/R scan) against real
MT5 price history, EURUSD + GOLD across M15/H1/H4/D1 (2018-2026).

**Support/resistance hypothesis -- tested properly, weak/inconclusive.**
Comparing each pattern's textbook-direction-alignment near a swing level
vs. away from one, across 402 pattern/timeframe/horizon combinations with
a real sample on both sides: mean alignment boost from being near a
level was +0.13 t-stat, median +0.17, and only 216/402 (53.7%) of combos
even had the boost in the expected direction. That's close to a coin
flip, not the strong confirmation the indicator's 1.5x S/R weight
multiplier currently assumes. Some individual patterns show a real,
large boost (Piercing Line, Hanging Man, several others), and some show
the OPPOSITE (S/R proximity making the signal worse or flipping its
sign) -- the effect is real for some patterns and absent or reversed for
others, not a universal rule. The multiplier is being kept in the
indicator for now (a real, if unproven, per-pattern effect exists in
several cases) but should not be read as validated across the board.

**Screening found real effects -- several running BACKWARDS from the
textbook label.** At EURUSD M15 specifically, with genuinely large
samples (n=1,000-19,000): Bearish Marubozu, Bullish Engulfing, Three
Inside Up, and Bearish Outside Candle all showed a statistically real
excess t-stat (|t|>3) in the OPPOSITE direction from their textbook
classification -- e.g. price tends to rise, not continue falling, after
a Bearish Marubozu at this timeframe. Hanging Man, by contrast, showed
the textbook-CORRECT (bearish) direction repeatedly and consistently
across EURUSD H1 and GOLD M15.

**Backtested with real cost -- almost all of the "wrong-direction"
contrarian bets lose money too.** Same "real signal, spread eats it"
shape this project has found repeatedly elsewhere (DXY/gold, triangular
correlation, Expeditors on the geopolitical extension). The raw edges
found in screening (0.01-0.02% per trade) are far smaller than even
EURUSD's tight round-trip cost. One case (shorting after a Bullish
Engulfing, M15, 1-bar hold) was a genuine outright bad trade, not just
an uneconomic one -- 25.9% win rate, -58.82% strategy return over 18,761
trades -- a useful reminder that a statistically significant NEGATIVE
mean doesn't guarantee a good win rate if the return distribution is
skewed (most individual trades can still lose while a minority of large
moves pull the mean down enough to be "significant").

**One real, standout winner: Evening Star, near a swing high, EURUSD
D1, 5-day hold.** 53 trades, 64.2% win rate, +3.90% strategy return vs.
buy-and-hold's -6.59% over the same trades' span, max drawdown 0.89%,
consistent sign both halves of the trade sequence. This is the one
candidate in the whole sweep that clears the full bar (beats
buy-and-hold, survives cost, consistent both halves) -- genuinely
promising, but n=53 is a real, stated sample-size caveat, same
discipline applied to every other small-n finding in this project.
Hanging Man near S/R at EURUSD H1 (5-bar hold) also beats buy-and-hold
and stays consistent, but the edge itself is thin (avg net +0.03%/trade)
-- a real lead, not yet a strong one.

**Practical takeaway for the indicator's weight table**: Evening Star
(especially at slower timeframes, near a level) deserves more credibility
than its current default weight; Hanging Man's textbook direction holds
up reasonably well; Bearish Marubozu, Bullish Engulfing, Three Inside Up,
and Bearish Outside Candle specifically at the M15 timeframe are NOT
supported at their current weight -- worth downgrading or flagging as
timeframe-specific in a future indicator revision, rather than assuming
one weight table generalizes across every timeframe the indicator gets
attached to.

## Candlestick pattern backtest, full follow-up (2026-08-18, same day): gating built and it works

Direct response to the user's ask to integrate the findings above into the
indicator itself, with a hard rule: "arrows should only form if there is
history of them working at that time frame otherwise they are wrong
signals to be looking at." Expanded from the 10 hand-picked cases above
to a REAL, complete sweep -- every pattern that cleared a sample floor
(n>=100) at every symbol/timeframe combo, 178 candidates, 131 successfully
backtested (textbook direction, real cost, one-position-at-a-time,
buy-and-hold benchmark, half-split consistency).

**Only 4 of 67 pattern/timeframe combinations actually held up**: Bullish
Engulfing @ D1, Evening Star @ D1, Morning Star @ D1, Tweezer Bottom @ H4
(win rate >52%, positive average net %, consistent sign across both
halves, n>=50). Everything else -- every M15 and H1 pattern tested,
without exception -- failed to clear that bar. The clearest single proof
this really is timeframe-specific, not just "some patterns are bad":
**Evening Star is validated at D1 but shows a consistently LOSING edge at
H1 on the same GOLD data** (n=2,300, avg -0.065%/trade) -- the identical
pattern, same symbol, opposite verdict, purely from the timeframe changing.

**Built into DAI_Candlesticks.mq5 v1.02**: `PatternValidatedAtTimeframe()`
hardcodes those 4 real results. New `InpRequireValidatedHistory` (default
true) suppresses the arrow+label entirely for any directional pattern
that hasn't cleared this bar at the chart's CURRENT timeframe -- including
every timeframe never backtested at all (M1/M5/M30/W1/MN1/etc.), since
"not tested" isn't "proven," matching the user's own framing exactly.
Neutral/indecision patterns (Doji, Harami, Spinning Top) are never
suppressed -- they aren't claiming a directional edge to begin with.
Validated patterns also get an `InpValidatedWeightBonus` (default 1.3x)
on top of the existing base x S/R weight, and `InpArrowMinWidth`/
`InpArrowMaxWidth` were widened (2-5 -> 1-8) -- both specifically to
widen the visual gap between "real, tested edge" and everything else,
per the user's explicit ask for more divergence in arrow size. A new
dashboard line reports how many patterns were suppressed each scan (and
flags outright when the current timeframe has never been backtested at
all) so a quiet chart reads as "working as designed," not broken.

**Does gating actually make progress, not just noise reduction?** Pooled
every trade across all 131 backtested combos (weighted by each combo's
own trade count, which means this is dominated by how often each
timeframe actually fires signals -- an honest reflection of what
"trading every arrow" really looks like, since M15 fires vastly more
often than D1/H4):

| | Total trades | Pooled win rate | Pooled avg net %/trade |
|---|---|---|---|
| UNGATED (every pattern, every timeframe -- the v1.00/v1.01 behaviour) | 245,718 | 29.2% | -0.035% |
| GATED (only the 4 validated combos -- v1.02 behaviour) | 1,112 | 50.0% | +0.041% |

Gating turns a clearly losing aggregate proposition into a real,
cost-adjusted, positive-expectancy one. The gated win rate (50.0%) is
close to a coin flip in absolute terms, but the average net edge is
genuinely positive after cost, on a real sample -- consistent with
everything else this whole investigation found: technical/candlestick
edges are rare, narrow, and highly timeframe-specific, but a small number
of them are real. The honest caveat: only 4 combos exist to gate TO, on
only 2 symbols -- this needs to be re-run as more symbols/timeframes get
backtested, and the validated list should grow (or shrink) as real
evidence accumulates, not stay fixed at today's 4.

**Also gated too aggressively at first** -- the original v1.02 design
suppressed any pattern that hadn't cleared the validated bar, which
conflated "tested and proven bad" with "never tested at all." Caught via
actually using the indicator (chart went quiet, pressure gauge sat near
zero) -- fixed by separating a REFUTED tier (58 combos, tested and shown
to consistently lose money, n>=50) from UNTESTED (everything else, shown
at normal weight, no penalty) -- only REFUTED patterns should stay
suppressed; UNTESTED just means the evidence base (2 symbols, 4
timeframes) hasn't reached them yet.

## Realistic trade simulation (2026-08-18, same day): does a genuine stop/target change the verdict?

Direct response to a real methodology critique: every result above used
a FIXED N-bar hold ("exit exactly N bars later regardless of price") --
not how any real trade is managed, and an empirical hold-length
sensitivity check proved the concern real (win rate nearly DOUBLED
between a 1-bar and 6-bar hold on every M15 pattern tested, though the
sign of the verdict never flipped across that range).

Built `run_realistic_backtest()` -- a genuine bar-by-bar walk-forward
with a structural stop (the pattern's own high/low, floored at 1.0x ATR
minimum distance -- same "unrealistic tight stop causes whipsaw death"
lesson this project already learned once, EMA-cross backtest v2's 25-pip
broker floor) and four real exit styles compared side by side: fixed
1.5R, fixed 2R, nearest-favorable-S/R-level target, and a breakeven-then-
ATR-trailing stop. Note on interpreting win rate: a 2R trade only needs
to win 33.3% of the time to be profitable in expectancy (breakeven win
rate = 1/(1+R)), not 50% -- judged every result on average net %/trade
after cost, not raw win rate against an unrelated 50% bar.

**M15 patterns confirmed still losing** under all four realistic exit
styles -- negative average return per trade throughout, consistent both
halves. This wasn't a fixed-hold artifact.

**D1/H4 patterns mostly reinforced, one clear stand-out**: GOLD D1
Morning Star is the strongest result in the whole investigation --
positive and consistent across every exit style tested, including
trailing (avg net/trade: +0.44% at 1.5R, +0.59% at 2R). EURUSD D1 Evening
Star and GOLD H4 Tweezer Bottom also held up. GOLD D1 Bullish Engulfing
is the weakest of the previously-validated four -- fails the
consistency check at 1.5R, worth a confidence downgrade.

**New finding: S/R-as-exit-target is the weakest of the four styles**,
not the strongest -- highest win rate every time (56-68%) but the
smallest average edge, and failed the consistency check in 3 of 4 D1/H4
cases. Targeting the nearest swing level takes profit early, so wins
happen more often but are smaller -- sometimes too small to matter.
Combined with the earlier entry-side finding (S/R proximity only a
coin-flip-level boost), this is now two independent tests pointing the
same way: S/R matters far less in this data than the textbook framing
assumes, in either role tested.

## Known limitations, stated plainly

- **GOLD's price history currently ends 2025-09-04** (whatever the M1
  export in the shared library was current to when this was built) while
  CrudeOIL (FRED) updates daily -- GOLD's `correlated/` rows past that date
  will show empty move columns until the library's GOLD history is
  refreshed from MT5 again.
- **NOAA's HURDAT2 best-track file lags by roughly a year** (quality
  control on official tracks takes time) -- very recent hurricanes won't
  appear until NOAA's next annual re-publish. `disaster_fetcher.py`
  discovers whatever the current file is by scraping NHC's own index page
  rather than a hardcoded filename, so it never silently goes stale.
- **The geopolitical country watchlist is deliberately narrow** (major
  oil producers, chokepoint states, active sanctions/conflict zones) --
  it will miss a conflict-relevant event involving a country not on that
  list. Edit `OIL_RELEVANT_COUNTRIES` in `geopolitical_fetcher.py` to widen it.
- **Weather is scoped to CrudeOIL's production/refining geography only**
  (Cushing OK, Midland TX, Houston TX, New Orleans LA) -- it does not
  attempt to explain GOLD moves, which aren't meaningfully weather-driven;
  GOLD's columns are included in `weather_vs_price.csv` mainly as a
  control/sanity-check (a real weather effect should show up on CrudeOIL
  and NOT meaningfully on GOLD).
- **The European energy candidate list is a broad-but-bounded broker
  symbol sweep, not exhaustive** -- `_RWE.DE`/`_ENGIE.FR` only have
  history from 2018/2019 (shorter than the weather data's 2016 start);
  `UK_100`/`_SHELL.AS`/`_TOTAL`/`ITALY_40`/`NED_25` were found in the
  same sweep but excluded from this test entirely because their broker
  history only starts 2022+, too short to test against a decade of
  weather data -- worth revisiting if this broker's history for those
  deepens later. `GERMANY_40` was also checked and excluded for a
  different reason: only 513 daily bars across a nominal 2010-2026
  range, suspiciously sparse (real gaps, not a full series) -- flagged,
  not silently used.
- **A move next to an event is a correlation, not a causal claim** -- the
  same overfitting/multiple-comparisons caution from the ML data-sources
  conversation applies directly here: eyeball a pattern, then validate it
  properly (out-of-sample, ideally as an actual EA backtest) before
  trusting it, the same rigor already used on every EA in this repo.

## Wired into dataset creation, not just standalone research (2026-08-20)

Everything above described standalone scan-and-backtest scripts -- useful
for finding a pattern, but not something a NADIR user building a training
dataset for their own symbol/model could actually turn on. That gap is
closed: `data_manager/alt_data_features.py` adds three new enrichment
modules to `nadir_orchestrator.py`'s existing Phase 6B menu (items 7-9,
alongside the economic calendar/holiday/volatility/fractional-diff/swap
modules already there), and to `scripts/build_dataset_noninteractive.py`'s
`--enrichment` flag:

- **Geopolitical** (`GeopoliticalFeatures`) -- reads the same daily GDELT
  conflict aggregate `event_price_correlator.py` already produces
  (`correlated/geopolitical_daily_vs_price.csv`) and adds continuous
  per-bar columns: conflict event count, Goldstein scale (min/mean),
  mentions/articles, average tone, distinct countries involved, and a
  5-day rolling conflict-count mean -- the "sustained pressure" reading
  Ephemeris's Syzygy section found actually held up, not just a single
  day's noise.
- **Weather** (`WeatherAnomalyFeatures`) -- reads the European sustained
  weather-spell file (`europe_weather_sustained_events.csv`) for
  continuous temp/wind/solar rolling z-scores, active spell length, and
  the compound cold-and-calm flag, plus a simple days-since-last-anomaly
  reading from the single-day event log as a complement. Region-agnostic,
  same as every other module here.
- **Central bank** (`CentralBankFeatures`) -- reads
  `central_bank_rate_events.csv`, filtered to whichever currency(ies) the
  target symbol actually involves (same `EURUSD` -> `EUR`/`USD` inference
  `EconomicCalendarFeatures` already uses), and adds the prevailing policy
  rate, days since the last decision, and whether it was a hike or a cut.

All three reuse the exact same free, no-key, already-scheduled data this
whole page documents -- no new source, no new cost, just a second consumer
of data that was previously only feeding the standalone scan scripts and
Ephemeris's public page. **Causality note**: every one of these is a daily
aggregate that isn't fully known until that day closes, so all three look
up features using the most recent day *strictly before* the bar's own
date (a one-day causal lag) -- the same discipline `volatility_forecast.py`
already applies to its own EWMA. Smoke-tested against real fetched CSVs
(not just synthetic data) before being wired into the orchestrator.

## Four more sources: positioning, macro, and volatility (2026-08-20)

Extends the same wiring with four genuinely different data types --
none of them news/weather/conflict, which is everything the pipeline had
covered until now. Same free-data principle, same enrichment-module
convention, added as Phase 6B items 10-13:

- **CFTC Commitment of Traders / positioning** (`cot_fetcher.py` +
  `COTFeatures`) -- large-speculator vs. commercial-hedger net positioning
  from CFTC's free "Legacy Futures Only" weekly report, filtered to
  whichever instrument the target symbol maps to (EUR/GBP/JPY/CHF/CAD/AUD
  futures, or GOLD/CRUDEOIL directly), plus a rolling 52-week z-score of
  how stretched that positioning is. **Real causality catch**: this
  report is dated to a Tuesday but not actually published by CFTC until
  the following Friday -- a real ~3 day delay unlike every other source
  here. `COTFeatures` uses a 4-day lag specifically for this, not the
  generic 1-day lag everything else uses; using 1 day would have quietly
  leaked a few days of lookahead.
- **Macro: yield curve + CPI** (`macro_fred_fetcher.py` + `MacroFeatures`)
  -- two more free FRED series (T10Y2Y, CPIAUCSL) on the same no-key CSV
  endpoint `central_bank_rate_fetcher.py` already used. Another real
  causality catch: FRED dates a CPI row to its *reference* month, but the
  BLS doesn't publish that figure until roughly two to three weeks into
  the *following* month -- `MacroFeatures` uses a deliberately
  conservative 45-day lag for CPI specifically (the yield curve, a daily
  market-priced series, uses the generic 1-day lag).
- **VIX** (`vix_fetcher.py` + `VixFeatures`) -- CBOE's own free historical
  VIX archive, the standard market-wide risk-appetite/regime read. Simplest
  of the four: a continuous daily series, generic 1-day lag.
- **EIA crude oil inventories** (`eia_fetcher.py` + `EIAFeatures`) -- the
  one source in this entire pipeline that isn't fully keyless: EIA's v2
  API has no anonymous CSV export the way FRED/CBOE/CFTC do, so this
  needs a free, instantly-approved API key (`EIA_API_KEY` env var, or
  saved via `utils.local_settings.save_local_setting('eia_api_key', ...)`).
  Deliberately built to degrade gracefully rather than fail: with no key
  configured, `fetch_and_update()` prints how to get one and returns
  cleanly (not counted as a refresh failure), and `EIAFeatures.enrich()`
  falls back to all-default columns rather than raising. A 6-day causal
  lag matches EIA's real ~5-6 day publish delay.

**A real bug found and fixed while confirming all of this actually
works**: running the full refresh end-to-end for the first time exposed
that three separate Open-Meteo-calling fetchers (the two weather sources
and the forecast-surprise one) were firing requests back-to-back with no
delay between them, which reliably tripped Open-Meteo's free-tier rate
limit (HTTP 429) partway through -- almost certainly why the scheduled
daily task's last two runs had silently failed. Fixed with a shared
`openmeteo_client.py` (a 1.5s delay before every request, plus
exponential-backoff retry on 429, honoring the API's own `Retry-After`
header) used by all three fetchers. Confirmed fixed by re-running the
full refresh twice after the fix: zero rate-limit failures either time.

All four new sources, plus the fix above, were verified against real
live data before being documented here -- not assumed to work from the
code alone. As of this entry: geopolitical, both weather sources,
central bank, macro, VIX, and CFTC COT all confirmed live and correctly
merging into a real dataset; EIA confirmed to degrade gracefully without
a key (not yet tested with a real key, since none was available at the
time).
