"""
Turns the alt-data research already living in `data_manager/alt_data/`
(geopolitical conflict via GDELT, European weather via Open-Meteo, central
bank rate decisions via FRED -- all free, all no-key, already fetched and
refreshed on a schedule by `alt_data/run_alt_data_refresh.py`) into real,
selectable feature columns for a NADIR user building a training dataset --
matching the enrichment-module convention already used by
`holiday_calendar.py`/`volatility_forecast.py`/etc: a small class with an
`__init__(...)` for config and an `enrich(df)` method that adds columns to
a time-indexed OHLCV dataframe.

Until now this research only ever fed two things: the standalone
Nadir alt_data/ scan-and-backtest scripts, and Ephemeris's public results
page. Neither of those lets a NADIR *user* actually add "was there elevated
conflict recently" or "is Europe in a sustained cold-and-calm spell" as a
feature column when building a dataset for their own symbol/model -- this
file is that missing wire-up. Reuses the already-fetched CSVs directly
rather than re-implementing any fetch/anomaly logic.

CAUSALITY -- read this before changing anything here:
Every one of these sources is a DAILY aggregate/event log (GDELT's daily
conflict count, a day's weather anomaly, a rate decision dated to its
announcement day) that isn't actually fully known until that calendar day
has closed. To avoid a subtle same-day lookahead leak, every enrich() here
looks up features using the most recent day STRICTLY BEFORE the bar's own
date (a one-day causal lag), the same discipline VolatilityForecast already
applies to its own EWMA ("forecast at t uses info through t-1 only"). This
is deliberately conservative -- it costs at most one day of freshness in
exchange for being certain nothing here is scored using same-day
information a real trade couldn't have had yet.
"""
import numpy as np
import pandas as pd
from pathlib import Path


def _causal_asof_merge(df, source_df, value_cols, lag_days=1):
    """Shared plumbing: for every bar in df (time-indexed), look up the most
    recent row in source_df (must have a 'date' column of dtype date/datetime)
    dated at least lag_days before that bar's own calendar date, and return
    a DataFrame of value_cols aligned back to df's original row order/index.
    Missing lookups (nothing in source_df old enough yet) come back as NaN,
    left for the caller to fill with an explicit, honest default.

    lag_days defaults to 1 (the generic "this source is a daily aggregate
    not fully known until that day closes" case). Override it when a
    source's real publish delay is longer than one day -- COTFeatures uses
    4, since CFTC's Tuesday report isn't actually published until Friday."""
    bar_dates = pd.Series(df.index.date, index=df.index)
    lookup_dates = pd.to_datetime(bar_dates) - pd.Timedelta(days=lag_days)

    bars = pd.DataFrame({"date": lookup_dates}).rename_axis("orig_idx").reset_index()
    bars = bars.sort_values("date")

    src = source_df.sort_values("date")
    merged = pd.merge_asof(bars, src[["date"] + value_cols], on="date", direction="backward")
    merged = merged.set_index("orig_idx").sort_index()
    return merged[value_cols]


class GeopoliticalFeatures:
    """
    Reads Nadir's own GDELT-derived daily conflict aggregate
    (data/alt_data/correlated/geopolitical_daily_vs_price.csv -- the small,
    version-controlled daily rollup event_price_correlator.py already
    derives from the much larger raw GDELT export in the shared Data
    Library) and turns it into continuous per-bar features: how much
    conflict is happening right now, and whether it's a sustained spell
    rather than a single noisy day -- the "cumulative pressure matters
    more than one day's reading" finding Ephemeris's Syzygy section
    documents from this same data.
    """

    FEATURE_COLS = [
        "conflict_event_count", "goldstein_min", "goldstein_mean",
        "total_mentions", "total_articles", "avg_tone", "countries_involved_count",
    ]

    def __init__(self, csv_path="data/alt_data/correlated/geopolitical_daily_vs_price.csv",
                 sustained_window_days=5):
        self.csv_path = Path(csv_path)
        self.sustained_window_days = sustained_window_days

    def _load(self):
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"[Geopolitical Features] No daily aggregate at {self.csv_path}. "
                f"Run python/src/data_manager/alt_data/run_alt_data_refresh.py first "
                f"(or event_price_correlator.py directly) to generate it -- free, no key."
            )
        g = pd.read_csv(self.csv_path, usecols=[
            "timestamp", "conflict_event_count", "goldstein_min", "goldstein_mean",
            "total_mentions", "total_articles", "avg_tone", "countries_involved",
        ])
        g["date"] = pd.to_datetime(g["timestamp"])
        g["countries_involved_count"] = (
            g["countries_involved"].fillna("").astype(str)
            .apply(lambda s: len([c for c in s.split(";") if c.strip()]))
        )
        g = g.sort_values("date").reset_index(drop=True)
        roll_col = f"conflict_count_roll{self.sustained_window_days}"
        g[roll_col] = g["conflict_event_count"].rolling(self.sustained_window_days, min_periods=1).mean()
        return g, roll_col

    def enrich(self, df):
        geo, roll_col = self._load()
        cols = self.FEATURE_COLS + [roll_col]
        prefixed = [f"geo_{c}" for c in cols]

        if geo.empty:
            print(f"    [!] Geopolitical daily aggregate is empty -- features will be all-default.")
            for col in prefixed:
                df[col] = 0.0
            return df

        looked_up = _causal_asof_merge(df, geo, cols)
        for src_col, out_col in zip(cols, prefixed):
            df[out_col] = looked_up[src_col].fillna(0.0).to_numpy()

        print(f"    [✔] Geopolitical features added: {len(prefixed)} columns "
              f"(GDELT daily aggregate, t-1 causal lag, {self.sustained_window_days}d rolling pressure)")
        return df


class WeatherAnomalyFeatures:
    """
    Reads the already-fetched European weather anomaly event logs (Open-
    Meteo, free, no key) and turns them into per-bar features: a
    continuous "how unusual is the sustained weather right now" reading
    (from the 5-day rolling spell file -- the version Ephemeris's Syzygy
    section found actually held up, unlike single-day readings) plus
    simple recency/count features from the single-day event log as a
    complement. Region-agnostic by design (matches every other module
    here in not assuming a target_symbol's specific geography) -- a user
    training a Europe-energy-adjacent symbol gets the raw signal either
    way; whether it's predictive for their specific instrument is exactly
    what their own model training/backtest is for.
    """

    def __init__(self,
                 sustained_csv_path="data/alt_data/europe_weather_sustained_events.csv",
                 single_day_csv_path="data/alt_data/europe_weather_events.csv"):
        self.sustained_csv_path = Path(sustained_csv_path)
        self.single_day_csv_path = Path(single_day_csv_path)

    def _load_sustained(self):
        if not self.sustained_csv_path.exists():
            return None
        s = pd.read_csv(self.sustained_csv_path, usecols=[
            "timestamp", "temp_roll_z", "wind_roll_z", "solar_roll_z",
            "spell_length_days", "is_sustained_cold_and_calm",
        ])
        s["date"] = pd.to_datetime(s["timestamp"])
        s["is_sustained_cold_and_calm"] = s["is_sustained_cold_and_calm"].astype(bool).astype(int)
        # Multiple regions can each start a spell on/around the same date --
        # collapse to the single most extreme reading per day so the causal
        # merge has one unambiguous row per calendar day, not an arbitrary pick.
        s["_extremity"] = s[["temp_roll_z", "wind_roll_z", "solar_roll_z"]].abs().max(axis=1)
        s = s.sort_values("_extremity").groupby("date", as_index=False).last()
        return s.sort_values("date").reset_index(drop=True)

    def _load_single_day(self):
        if not self.single_day_csv_path.exists():
            return None
        e = pd.read_csv(self.single_day_csv_path, usecols=["timestamp", "region"])
        e["date"] = pd.to_datetime(e["timestamp"])
        counts = e.groupby("date").size().rename("event_count").reset_index()
        return counts.sort_values("date").reset_index(drop=True)

    def enrich(self, df):
        added = 0
        sustained = self._load_sustained()
        if sustained is not None and not sustained.empty:
            cols = ["temp_roll_z", "wind_roll_z", "solar_roll_z", "spell_length_days", "is_sustained_cold_and_calm"]
            looked_up = _causal_asof_merge(df, sustained, cols)
            df["wx_temp_roll_z"] = looked_up["temp_roll_z"].fillna(0.0).to_numpy()
            df["wx_wind_roll_z"] = looked_up["wind_roll_z"].fillna(0.0).to_numpy()
            df["wx_solar_roll_z"] = looked_up["solar_roll_z"].fillna(0.0).to_numpy()
            df["wx_active_spell_length_days"] = looked_up["spell_length_days"].fillna(0.0).to_numpy()
            df["wx_is_sustained_cold_and_calm"] = looked_up["is_sustained_cold_and_calm"].fillna(0.0).to_numpy()
            added += 5
        else:
            print(f"    [!] No sustained weather spell file at {self.sustained_csv_path} -- "
                  f"skipping the roll-z features (run run_alt_data_refresh.py to generate it).")

        single_day = self._load_single_day()
        if single_day is not None and not single_day.empty:
            bar_dates = pd.Series(df.index.date, index=df.index)
            lookup_dates = pd.to_datetime(bar_dates) - pd.Timedelta(days=1)
            bars = pd.DataFrame({"date": lookup_dates}).rename_axis("orig_idx").reset_index().sort_values("date")
            event_dates = single_day["date"].sort_values()
            merged = pd.merge_asof(bars, event_dates.to_frame("event_date"),
                                    left_on="date", right_on="event_date", direction="backward")
            days_since = (merged["date"] - merged["event_date"]).dt.days
            days_since_series = pd.Series(days_since.to_numpy(), index=bars["orig_idx"].to_numpy())
            df["wx_days_since_last_anomaly"] = days_since_series.sort_index().fillna(-1).to_numpy()
            added += 1
        else:
            print(f"    [!] No single-day weather event file at {self.single_day_csv_path} -- "
                  f"skipping wx_days_since_last_anomaly.")

        print(f"    [✔] Weather anomaly features added: {added} columns (Open-Meteo, t-1 causal lag)")
        return df


class CentralBankFeatures:
    """
    Reads the already-fetched central bank rate-decision log (FRED's
    DFEDTARU/ECBDFR series, free, no key -- see
    central_bank_rate_fetcher.py) filtered to whichever currency(ies) the
    target symbol actually involves, and turns it into per-bar features:
    the prevailing policy rate, and how long it's been since the last
    move and in which direction. Same currency-inference convention
    EconomicCalendarFeatures already uses (a 6-letter FX symbol is two
    3-letter ISO codes back to back), so this degrades gracefully for a
    non-FX symbol (index/commodity) rather than raising.
    """

    def __init__(self, target_symbol, csv_path="data/alt_data/central_bank_rate_events.csv",
                 relevant_currencies=None):
        self.symbol = target_symbol.upper()
        self.csv_path = Path(csv_path)
        self.relevant_currencies = relevant_currencies or self._infer_currencies(self.symbol)

    @staticmethod
    def _infer_currencies(symbol):
        if len(symbol) == 6 and symbol.isalpha():
            return [symbol[:3], symbol[3:]]
        return [symbol]

    def _load(self):
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"[Central Bank Features] No rate-decision log at {self.csv_path}. "
                f"Run central_bank_rate_fetcher.py (or run_alt_data_refresh.py) first -- free, no key."
            )
        cb = pd.read_csv(self.csv_path)
        cb["currency"] = cb["currency"].astype(str).str.upper().str.strip()
        cb = cb[cb["currency"].isin(self.relevant_currencies)].copy()
        cb["date"] = pd.to_datetime(cb["timestamp"])
        cb["is_hike"] = (cb["direction"] == "hike").astype(int)
        cb["is_cut"] = (cb["direction"] == "cut").astype(int)
        # If both currencies in the pair had decisions on the same day, keep
        # the larger-magnitude move -- an arbitrary tie almost never happens
        # in practice (FOMC/ECB meet on different calendars) but the
        # dedup has to resolve one way, not silently drop a real row.
        cb = cb.sort_values("rate_change_pct", key=lambda s: s.abs())
        cb = cb.groupby("date", as_index=False).last()
        return cb.sort_values("date").reset_index(drop=True)

    def enrich(self, df):
        cb = self._load()
        cols = ["rate_change_pct", "new_rate_pct", "is_hike", "is_cut"]
        prefixed = ["cb_last_change_pct", "cb_prevailing_rate_pct", "cb_last_was_hike", "cb_last_was_cut"]

        if cb.empty:
            print(f"    [!] No central bank decisions found for currencies {self.relevant_currencies} "
                  f"-- features will be all-default.")
            for col in prefixed:
                df[col] = 0.0
            df["cb_days_since_last_decision"] = -1
            return df

        looked_up = _causal_asof_merge(df, cb, cols)
        for src_col, out_col in zip(cols, prefixed):
            df[out_col] = looked_up[src_col].fillna(0.0).to_numpy()

        bar_dates = pd.Series(df.index.date, index=df.index)
        lookup_dates = pd.to_datetime(bar_dates) - pd.Timedelta(days=1)
        bars = pd.DataFrame({"date": lookup_dates}).rename_axis("orig_idx").reset_index().sort_values("date")
        merged = pd.merge_asof(bars, cb[["date"]].rename(columns={"date": "decision_date"}),
                                left_on="date", right_on="decision_date", direction="backward")
        days_since = (merged["date"] - merged["decision_date"]).dt.days
        days_since_series = pd.Series(days_since.to_numpy(), index=bars["orig_idx"].to_numpy())
        df["cb_days_since_last_decision"] = days_since_series.sort_index().fillna(-1).to_numpy()

        print(f"    [✔] Central bank features added: {len(prefixed) + 1} columns "
              f"(currencies={self.relevant_currencies}, t-1 causal lag)")
        return df


class MacroFeatures:
    """
    Reads macro_fred_fetcher.py's two continuous FRED series (10y-2y yield
    curve, headline CPI) and adds them as per-bar level + day-over-day (or
    month-over-month) change features.

    CAUSALITY NOTE SPECIFIC TO THIS CLASS: the two series have very
    different real-world publish delays, so they do NOT share a single
    lag the way GeopoliticalFeatures/WeatherAnomalyFeatures do:
    - Yield curve: a market-priced daily series, effectively known by
      the end of the day it's dated -- the generic 1-day lag applies.
    - CPI: FRED dates each observation to its REFERENCE month (e.g. the
      "2026-07-01" row is July's figure), but the BLS doesn't actually
      publish that figure until roughly two to three weeks into the
      FOLLOWING month. Using a 1-day lag here would leak ~6 weeks of
      lookahead. A deliberately conservative 45-day lag is used instead
      -- costs some freshness, guarantees nothing here could describe a
      CPI print before it was real-world public.
    """

    CPI_LAG_DAYS = 45

    def __init__(self, csv_path="data/alt_data/macro_fred_events.csv"):
        self.csv_path = Path(csv_path)

    def _load(self):
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"[Macro Features] No FRED series file at {self.csv_path}. "
                f"Run macro_fred_fetcher.py (or run_alt_data_refresh.py) first -- free, no key."
            )
        m = pd.read_csv(self.csv_path)
        m["date"] = pd.to_datetime(m["timestamp"])
        return m

    def enrich(self, df):
        m = self._load()
        added = 0

        yc = m[m["series"] == "yield_curve_10y2y"].sort_values("date").copy()
        if not yc.empty:
            yc["change_1d"] = yc["value"].diff()
            looked_up = _causal_asof_merge(df, yc.rename(columns={"value": "yc_value"}),
                                            ["yc_value", "change_1d"], lag_days=1)
            df["macro_yield_curve_10y2y"] = looked_up["yc_value"].fillna(0.0).to_numpy()
            df["macro_yield_curve_change_1d"] = looked_up["change_1d"].fillna(0.0).to_numpy()
            added += 2
        else:
            print(f"    [!] No yield curve rows in {self.csv_path} -- skipping those columns.")

        cpi = m[m["series"] == "cpi_inflation"].sort_values("date").copy()
        if not cpi.empty:
            cpi["yoy_pct"] = cpi["value"].pct_change(12) * 100  # 12 monthly obs = year-over-year
            looked_up = _causal_asof_merge(df, cpi.rename(columns={"value": "cpi_value"}),
                                            ["cpi_value", "yoy_pct"], lag_days=self.CPI_LAG_DAYS)
            df["macro_cpi_index"] = looked_up["cpi_value"].fillna(0.0).to_numpy()
            df["macro_cpi_yoy_pct"] = looked_up["yoy_pct"].fillna(0.0).to_numpy()
            added += 2
        else:
            print(f"    [!] No CPI rows in {self.csv_path} -- skipping those columns.")

        print(f"    [✔] Macro features added: {added} columns "
              f"(yield curve t-1 lag, CPI t-{self.CPI_LAG_DAYS} lag -- real BLS publish delay)")
        return df


class VixFeatures:
    """Reads vix_fetcher.py's free CBOE VIX history and adds it as a
    per-bar level + 1-day change -- the standard market-wide risk-
    appetite/regime read. Same 1-day causal lag as price data itself
    (VIX's close is knowable by the end of the day it's dated, same as
    any other end-of-day series already used elsewhere in this pipeline)."""

    def __init__(self, csv_path="data/alt_data/vix_events.csv"):
        self.csv_path = Path(csv_path)

    def _load(self):
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"[VIX Features] No VIX history file at {self.csv_path}. "
                f"Run vix_fetcher.py (or run_alt_data_refresh.py) first -- free, no key."
            )
        v = pd.read_csv(self.csv_path, usecols=["timestamp", "close"])
        v["date"] = pd.to_datetime(v["timestamp"])
        v = v.sort_values("date")
        v["change_1d"] = v["close"].diff()
        return v

    def enrich(self, df):
        v = self._load()
        if v.empty:
            print(f"    [!] VIX history is empty -- features will be all-default.")
            df["vix_close"] = 0.0
            df["vix_change_1d"] = 0.0
            return df

        looked_up = _causal_asof_merge(df, v.rename(columns={"close": "vix_close_src"}),
                                        ["vix_close_src", "change_1d"], lag_days=1)
        df["vix_close"] = looked_up["vix_close_src"].fillna(0.0).to_numpy()
        df["vix_change_1d"] = looked_up["change_1d"].fillna(0.0).to_numpy()

        print(f"    [✔] VIX features added: 2 columns (CBOE, t-1 causal lag)")
        return df


class COTFeatures:
    """
    Reads cot_fetcher.py's CFTC Commitment of Traders positioning log,
    filtered to whichever instrument the target symbol actually maps to
    (an FX pair maps to whichever of its two currencies has a listed
    futures contract -- USD itself has no direct legacy-report entry;
    GOLD/CRUDEOIL match directly by name), and adds large-speculator
    positioning as per-bar features plus a rolling extremity z-score --
    the classic "positioning is stretched, a reversal is more likely"
    COT read.

    CAUSALITY: uses a 4-day lag, not the generic 1-day one -- see
    cot_fetcher.py's own docstring. The report is dated to a Tuesday but
    not actually published until the following Friday.
    """

    LAG_DAYS = 4
    ZSCORE_WINDOW = 52  # ~1 year of weekly reports

    def __init__(self, target_symbol, csv_path="data/alt_data/cot_events.csv", symbol_override=None):
        self.symbol = target_symbol.upper()
        self.csv_path = Path(csv_path)
        self.cot_symbol = symbol_override or self._infer_cot_symbol(self.symbol)

    @staticmethod
    def _infer_cot_symbol(symbol):
        from data_manager.alt_data.cot_fetcher import WATCHLIST
        if symbol in WATCHLIST:
            return symbol
        if len(symbol) == 6 and symbol.isalpha():
            base, quote = symbol[:3], symbol[3:]
            for ccy in (base, quote):
                if ccy in WATCHLIST:
                    return ccy
        return None

    def _load(self):
        if self.cot_symbol is None:
            return pd.DataFrame()
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"[COT Features] No CFTC COT file at {self.csv_path}. "
                f"Run cot_fetcher.py (or run_alt_data_refresh.py) first -- free, no key."
            )
        c = pd.read_csv(self.csv_path)
        c = c[c["symbol"] == self.cot_symbol].copy()
        c["date"] = pd.to_datetime(c["timestamp"])
        c = c.sort_values("date")
        c["net_pct_oi_zscore"] = (
            (c["noncomm_net_pct_oi"] - c["noncomm_net_pct_oi"].rolling(self.ZSCORE_WINDOW, min_periods=8).mean())
            / c["noncomm_net_pct_oi"].rolling(self.ZSCORE_WINDOW, min_periods=8).std().replace(0, pd.NA)
        )
        return c

    def enrich(self, df):
        if self.cot_symbol is None:
            print(f"    [!] No CFTC-listed instrument matches '{self.symbol}' -- COT features will be all-default.")
            for col in ("cot_noncomm_net", "cot_noncomm_net_pct_oi", "cot_comm_net",
                        "cot_open_interest", "cot_net_pct_oi_zscore"):
                df[col] = 0.0
            return df

        c = self._load()
        cols = ["noncomm_net", "noncomm_net_pct_oi", "comm_net", "open_interest_all", "net_pct_oi_zscore"]
        prefixed = ["cot_noncomm_net", "cot_noncomm_net_pct_oi", "cot_comm_net",
                    "cot_open_interest", "cot_net_pct_oi_zscore"]

        if c.empty:
            print(f"    [!] No COT rows found for '{self.cot_symbol}' -- features will be all-default.")
            for col in prefixed:
                df[col] = 0.0
            return df

        looked_up = _causal_asof_merge(df, c, cols, lag_days=self.LAG_DAYS)
        for src_col, out_col in zip(cols, prefixed):
            df[out_col] = looked_up[src_col].fillna(0.0).to_numpy()

        print(f"    [✔] COT features added: {len(prefixed)} columns "
              f"(instrument={self.cot_symbol}, t-{self.LAG_DAYS}d causal lag -- real CFTC publish delay)")
        return df


class EIAFeatures:
    """Reads eia_fetcher.py's weekly US crude oil inventory series, if
    it's been fetched (needs a free registered API key -- see that
    module's docstring; gracefully all-default if the file doesn't
    exist rather than raising, since not every user will have configured
    a key). CAUSALITY: 6-day lag -- EIA publishes a Friday-dated report
    the following Wednesday, a real ~5-6 day delay."""

    LAG_DAYS = 6

    def __init__(self, csv_path="data/alt_data/eia_crude_stocks_events.csv"):
        self.csv_path = Path(csv_path)

    def enrich(self, df):
        if not self.csv_path.exists():
            print(f"    [!] No EIA data file at {self.csv_path} (needs a free API key -- see "
                  f"eia_fetcher.py) -- features will be all-default.")
            df["eia_crude_stocks"] = 0.0
            df["eia_crude_stocks_change"] = 0.0
            return df

        e = pd.read_csv(self.csv_path, usecols=["timestamp", "value"])
        e["date"] = pd.to_datetime(e["timestamp"])
        e = e.sort_values("date")
        e["change"] = e["value"].diff()

        if e.empty:
            df["eia_crude_stocks"] = 0.0
            df["eia_crude_stocks_change"] = 0.0
            return df

        looked_up = _causal_asof_merge(df, e.rename(columns={"value": "stocks_value"}),
                                        ["stocks_value", "change"], lag_days=self.LAG_DAYS)
        df["eia_crude_stocks"] = looked_up["stocks_value"].fillna(0.0).to_numpy()
        df["eia_crude_stocks_change"] = looked_up["change"].fillna(0.0).to_numpy()

        print(f"    [✔] EIA features added: 2 columns (t-{self.LAG_DAYS}d causal lag -- real publish delay)")
        return df
