# The-DAI-NADIR | Data Orchestration Pipeline

This repository is the **Data Factory** of the DAI ecosystem: it turns raw,
high-frequency market data into stationary, robust-scaled, labeled datasets
ready for training in **The-DAI-AZIMUTH**, and (as of 2026-08-20) lets you
merge free, real-world alt-data — geopolitical conflict, weather, central
bank policy, macro indicators, VIX, and futures positioning — straight into
those datasets as real feature columns.


---

## Before you start

> **Not financial advice.** NADIR is a data-preparation tool for building
> machine-learning datasets. It doesn't make trading decisions, and nothing in
> this repository is investment advice. Any results mentioned in the docs are
> hypothetical backtests. Trading carries a real risk of loss; you're
> responsible for how you use it.

**What's included:** all the code, scripts, tests and docs, plus small
example files. **No market data is included.** You supply or generate it:

| Data | How you get it | Needed for |
|---|---|---|
| Your price history (M1 bars) | Export from your own MetaTrader 5 terminal and broker (see **Building a dataset**). Put it in a folder named `DAI-DataLibrary` **next to** this repo folder, at `DAI-DataLibrary/raw/{asset class}/{SYMBOL}/` | Everything |
| Alt-data feeds (weather, geopolitics, macro, VIX, COT, EIA, disasters) | `python python/src/data_manager/alt_data/run_alt_data_refresh.py` | Enrichment modules 7-13 (optional) |
| Economic calendar | `python scripts/rebuild_calendar.py` (~5-10 min), or let NADIR offer to build it when you pick module 1 | Enrichment module 1 (optional) |

**Data sources and their terms.** NADIR only downloads from free, public
sources, but each has its own terms of use. The data you generate is for your
own use; check the source's terms before you republish or sell it.

| Source | Used for | Notes |
|---|---|---|
| Your broker (via MetaTrader 5) | Price history | Usually licensed for your own use only |
| Forex Factory (archive on Hugging Face, calendar pages, weekly feed) | Economic calendar | Don't redistribute; fetches are rate-limited |
| FRED (St. Louis Fed) | Macro, central-bank rates, oil price | Some series are copyrighted by third parties |
| Cboe | VIX | Cboe's terms limit redistribution |
| Open-Meteo | Weather | CC BY 4.0; free API tier is for non-commercial use |
| GDELT | Geopolitical events | Open, with attribution |
| CFTC, EIA, USGS, NOAA | Positioning, crude stocks, earthquakes, hurricanes | US government public data (EIA needs a free API key) |

---

## Quick Start — install and run, step by step

1. Clone (or download) this repository, and open the folder in VS Code.
2. Open the built-in terminal (`` Ctrl+` `` or **Terminal → New Terminal**),
   and make sure it's set to **PowerShell** (Windows) or **zsh/bash**
   (macOS/Linux) in the dropdown on the right.
3. Confirm your prompt is sitting at the repo root:
   ```
   PS C:\Users\YourName\Repos\The-DAI-NADIR>
   ```
4. Run the setup script — this creates a `.venv` virtual environment and
   installs everything in `requirements.txt`:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process -Force
   .\setup_env.ps1
   ```
   You should see `SUCCESS: Environment is locked, stable, and complete.`
   at the end. If it fails, the error it prints is the actual problem —
   most commonly a missing MetaTrader 5 terminal install (see
   **Prerequisites & restrictions** below).
5. Run the orchestrator:
   ```powershell
   .\run_nadir.ps1
   ```
   (equivalent to `.\.venv\Scripts\python.exe .\python\src\data_manager\nadir_orchestrator.py`,
   which is what `run_nadir.ps1` actually calls)
6. From here the script is fully interactive — it asks which symbol,
   timeframe(s), and options you want at each step. See **Building a
   dataset, step by step** below for what those steps actually mean.

That's the whole install path. Nothing else needs to be configured to get
a first dataset built with core features (price, technicals, labels) — the
alt-data enrichment modules below are optional extras layered on top.
The economic calendar is optional too: build it once with
`python scripts/rebuild_calendar.py` only if you want the Economic Calendar
module (see `data/calendar/README.md`).

---

## Prerequisites & restrictions — read before you start

- **Windows + PowerShell** is the tested/documented path (`.ps1` setup
  scripts, `.venv` convention). macOS/Linux can run the same Python
  underneath, but you'll need to adapt the setup commands yourself —
  not tested here.
- **A MetaTrader 5 terminal + broker account** is needed for two things:
  exporting your own raw M1 price history into the shared Data Library
  (see **Building a dataset, step by step** below), and a
  couple of enrichment modules that query live broker values (Swap/
  Rollover Cost, via `mt5.symbol_info()`). Everything else works without
  MT5 running.
- **Every alt-data source is free**, but two have a real prerequisite
  worth knowing before you pick them:
  - **EIA Crude Oil Inventories** needs a free, instantly-approved API
    key (registration only, no cost) — see the Enrichment Modules table
    below. Every other source needs nothing at all: no key, no signup.
  - **Cross-Asset Context** needs other symbols already run through
    Nadir first (it compares against your own prior output, not an
    external source).
- **CFTC positioning (COT) history is scoped to 2016-present** by
  default, matching this project's existing "start narrow" convention
  for GOLD's own coverage — configurable via `cot_fetcher.py`'s
  `start_year` if you need it earlier.

---

## Pipeline Architecture

The core pipeline is coordinated by `nadir_orchestrator.py`, which runs
five main programs in a strict linear sequence, then an optional
enrichment phase (see below) before final labeling and packaging.

### 1. Data Analyser (`data_analyser.py`)
- **Role**: Quality control & standardization.
- **Input**: MT5 bar exports staged into `data/raw/{SYMBOL}/` from the
  Data Library at the start of each run. Any CSV without a TIME column
  (e.g. the daily price caches the alt-data scripts keep in the same
  library folders) is skipped; several exports for one symbol are merged.
- **Logic**: Standardizes inconsistent headers (e.g. `TICKVOL` →
  `tick_volume`), reconstructs timestamps from Date/Time columns, removes
  overlaps and duplicate entries.
- **Output**: `data/interim/cleaned_{SYMBOL}_M1.parquet`.

### 2. Base Resampler (`base_resampler.py`)
- **Role**: The timeframe architect.
- **Input**: Cleaned M1 data from `data/interim/`.
- **Logic**: Aggregates into your chosen timeframe(s) with
  right-labeled, right-closed bars, and injects temporal features (hour,
  day of week, trading session).
- **Output**: `data/resampled/resampled_{SYMBOL}_{TF}.csv`.

### 3. Feature Factory (`feature_factory.py`)
- **Role**: Signal engineering.
- **Input**: Resampled OHLC data.
- **Logic**: Technical indicators (EMAs, MACD, RSI) plus relative
  features (e.g. distance from the 200 EMA) so the model focuses on
  patterns rather than absolute price levels.
- **Output**: `data/features/feat_{SYMBOL}_{TF}.csv`.

### 4. Ultimate Labeller (`data_labeller.py`)
- **Role**: The decision engine.
- **Input**: Engineered features.
- **Logic**: Triple-barrier labelling with auto-optimization across
  percentiles to hit a healthy signal-to-noise class balance
  (20-35% buy/sell).
- **Output**: `data/targets/labeled_features_{SYMBOL}_{TF}.csv`.

### 5. Advanced Agnostic Cleaner (`data_cleaner.py`)
- **Role**: Final ML-prep & repo sync.
- **Input**: Labeled features.
- **Logic**: Enforces stationarity (drops raw OHLC/EMAs), robust scaling
  (median + IQR), and a temporal train (70%) / validation (15%) /
  holdout (15%) split.
- **Output**: Syncs final files to `data/training_ready/` and mirrors
  them to the shared Data Library for Azimuth.

---

## Enrichment Modules (Phase 6B) — including alt-data feature merge

Between labelling and final packaging, the orchestrator offers an
optional enrichment phase: pick any combination of the modules below by
number, and each one's columns get merged straight into your dataset. All
of them apply a **causal lag** appropriate to how quickly that source's
real-world data is actually known — never same-day, and longer where a
source's true publish delay demands it (see each module's own docstring
in `python/src/data_manager/alt_data_features.py` for the exact reasoning).

| # | Module | What it adds | Cost / restriction |
|---|---|---|---|
| 1 | Economic Calendar | Scheduled high-impact event timing (never outcomes) | Free, no key -- **optional one-time build** (~5-10 min, `scripts/rebuild_calendar.py`; NADIR offers to do it when you pick this module) |
| 2 | Holiday / Illiquid Session Calendar | Bank holiday & low-liquidity session flags | Free (CSV you maintain) |
| 3 | Cross-Asset Context | Correlation vs. other symbols already run through Nadir | Needs those other symbols built first |
| 4 | Volatility Forecast | EWMA one-step-ahead volatility | Free, no key |
| 5 | Fractional Differentiation | Stationary long-memory price series | Free, no key |
| 6 | Swap / Rollover Cost | Broker swap points awareness | Needs a running MT5 terminal (or manual entry) |
| 7 | Geopolitical Conflict | GDELT daily conflict pressure + 5-day rolling intensity | Free, no key |
| 8 | European Weather Anomaly | Open-Meteo sustained temp/wind/solar spells | Free, no key |
| 9 | Central Bank Rate Decisions | FRED Fed/ECB policy rate + recency | Free, no key |
| 10 | Macro (Yield Curve + CPI) | FRED 10y-2y spread + inflation, correctly lagged to real publish dates | Free, no key |
| 11 | VIX | CBOE risk-appetite/regime read | Free, no key |
| 12 | CFTC Positioning (COT) | Large-speculator net positioning, correctly lagged to the real ~3-day CFTC publish delay | Free, no key |
| 13 | EIA Crude Oil Inventories | Weekly US crude stocks | Free, but **needs a registered API key** (~30s signup, no cost — see `eia_fetcher.py`) |

**Keeping the alt-data sources fresh**: modules 7-13 (plus a few
research-only sources not exposed as features yet) are refreshed by one
command:
```powershell
python python\src\data_manager\alt_data\run_alt_data_refresh.py
```
or automatically, daily, via the `NADIR_AltData_DailyRefresh` scheduled
task — register it once with `.\register_alt_data_task.ps1`. Every
fetcher is incremental (only pulls what's new since last run), so this
is cheap to run daily after the first historical backfill. See
`data/alt_data/README.md` for the full technical detail, methodology,
and every backtest result this data has actually produced so far.

---

## Building a dataset, step by step

1. **Get raw data**: in MT5, set **Tools → Options → Charts → Max bars
   in chart** to Unlimited, then **Symbols (Ctrl+U) → Bars** tab → pick
   the symbol, **M1**, your date range → **Request** → **Export Bars**.
   Put the CSV in the Data Library (OneDrive) at
   `DAI-DataLibrary/raw/{asset class}/{SYMBOL}/`, e.g.
   `raw/energy/CRUDEOIL/`. The folder name becomes the symbol name
   (and is what COT matches on — `CRUDEOIL` for WTI), whatever the
   broker calls it.
2. **Run the orchestrator**:
   ```powershell
   .\run_nadir.ps1
   ```
3. Answer the prompts: symbol, primary timeframe (+ optional
   multi-timeframe context), then Phase 6B's enrichment menu above —
   pick any combination, including any of the alt-data modules, or none
   at all for a price-only dataset.
4. The finished dataset lands in `data/training_ready/` and is mirrored
   to the shared Data Library for Azimuth to pick up.

**Non-interactive / scripted builds**: `scripts/build_dataset_noninteractive.py`
runs the same pipeline with command-line flags instead of prompts —
see its own docstring for the full `--enrichment` list (all 13 modules
above are supported, using their real default paths).

---

## Repository Structure

```text
├── python/src/
│   ├── data_manager/
│   │   ├── nadir_orchestrator.py      # Main interactive pipeline entrypoint
│   │   ├── alt_data_features.py       # Alt-data -> dataset feature merge (modules 7-13 above)
│   │   ├── economic_calendar.py, holiday_calendar.py, cross_asset_context.py,
│   │   │   volatility_forecast.py, fractional_diff.py, swap_cost.py   # Modules 1-6
│   │   └── alt_data/                  # Alt-data fetchers, scanners, and backtests -- see its own README
│   └── utils/                          # Shared helpers (Data Library discovery, local machine config)
├── scripts/                            # Standalone/diagnostic entrypoints not part of the interactive flow
│   ├── build_dataset_noninteractive.py # Non-interactive equivalent of nadir_orchestrator.py's main()
│   ├── rebuild_calendar.py             # Optional: build/validate the economic calendar
│   ├── cleanup_nadir.py                # Shielded wipe of interim data folders
│   ├── test_mt5.py                     # MT5 connectivity smoke test
│   └── batch_builds/                   # Back-to-back orchestrator runs fed from saved prompt answers
├── data/
│   ├── raw/{SYMBOL}/                   # Per-run staging copy from the Data Library (not the source of truth)
│   ├── alt_data/                       # Alt-data fetcher output + its own detailed README
│   ├── training_ready/                 # Final packaged datasets
│   └── calendar/                       # Economic/holiday calendar CSVs
├── setup_env.ps1                       # Creates .venv, installs requirements.txt
├── run_nadir.ps1                       # Runs the interactive orchestrator
├── run_alt_data_refresh.ps1            # Runs the alt-data refresh once
├── register_alt_data_task.ps1          # Registers the daily scheduled refresh task
└── requirements.txt
```

---

## Ecosystem Architecture

- **Nadir** (this repo): The Data Factory — feature engineering,
  multi-timeframe resampling, structural labeling, and (now) alt-data
  feature merging.
- **Azimuth**: The Training Ground — model training, feature curation,
  auditing, and backtesting.
- **Zenith**: The Production Execution Engine — live connectivity, risk
  containment, order routing.
- **Ephemeris**: The Watchtower — a public results page and project
  diary drawing on this repo's own alt-data research.

---

## License

NADIR is **source-available** under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md). Copyright (c) 2026 Solas33 Atelier Limited.

- **Free** for personal use, study, research, hobby projects, and noncommercial
  organisations (charities, schools, public research bodies), including
  changing the code for those purposes.
- **Any commercial use** (using it in or for a business, in a paid product or
  service, or to trade on behalf of others) needs a separate commercial
  license. Contact **hello@solas33.com**.
- If you share it or your changes, keep the license and the
  `Required Notice` line with it.

This is not an "open source" license in the OSI sense. See [LICENSE.md](LICENSE.md)
for the exact terms.
