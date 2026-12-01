"""
LiveFeatureBuilder -- turns a rolling M1 OHLC buffer into the SAME feature
schema nadir_orchestrator.py's batch pipeline produces in training_ready.csv,
for exactly one purpose: scoring the most recent closed bar with an
already-trained model (Azimuth's gauge_predictor.py). Built 2026-08-07 to
replace gauge_predictor.py's honest NotImplementedError stub.

DESIGN PRINCIPLE: reuse the batch pipeline's own classes/functions
UNCHANGED wherever they expose a pure df-in/df-out method (FeatureFactory.
calculate_indicators, BaseResampler.resample_data, every enrichment
module's .enrich(df), AdvancedAgnosticCleaner._purge_leaking_features) --
this is the only way to guarantee zero train-serve skew. Where a class is
file-in/file-out only (DataIntegrator, QuantumFeatureEngineer), this module
points it at an ISOLATED scratch directory tree (never the real data/
folders another Nadir batch run might be using) and feeds it small rolling
buffers instead of full history, rather than reimplementing its logic by
hand.

HONEST COVERAGE GAP: 2 of the 6 optional enrichment modules
(cross_asset_context, swap_cost) need config that isn't recoverable from
records -- cross_asset's context_symbols and swap_cost's actual broker
swap points were never persisted anywhere retrievable at inference time
(nadir_orchestrator.py's manifest.json only records WHICH module names
were enabled, not their per-run arguments). Those columns are left absent
here; RegimeModelBank.predict() in gauge_predictor.py already reindexes
onto the model's trained feature list and fills anything missing with 0.0
-- a defensible neutral value for a correlation-style/swap-cost-style
feature, but an approximation worth knowing about, not a silent one.

MINIMUM BUFFER: needs enough M1 history for the slowest rolling window any
downstream step uses. The dominant one is an 81m context timeframe's
ema_200 (81 * 200 = 16,200 minutes ~ 11.3 days); FractionalDifferentiation's
max_window=500 and VolatilityForecast's percentile_window=250 are much
smaller at primary-tf granularity. DEFAULT_M1_BUFFER_BARS below adds
generous margin on top of the 81m/ema_200 case.
"""
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_SRC_ROOT = Path(__file__).resolve().parents[1]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from data_manager.base_resampler import BaseResampler
from data_manager.feature_factory import FeatureFactory
from data_manager.data_integration import DataIntegrator
from data_manager.quantum_feature_engineer import QuantumFeatureEngineer
from data_manager.data_cleaner import AdvancedAgnosticCleaner
from data_manager.data_regime import DataRegimeTagger
from data_manager.economic_calendar import EconomicCalendarFeatures
from data_manager.holiday_calendar import HolidayCalendar
from data_manager.volatility_forecast import VolatilityForecast
from data_manager.fractional_diff import FractionalDifferentiation

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_M1_BUFFER_BARS = 45_000  # ~31 days -- generous margin over the 81m/ema_200 case

# Modules confirmed reproducible from defaults alone (see nadir_orchestrator.py's
# Phase 6B: volatility_forecast is passed an EMPTY config dict there, so its
# constructor defaults ARE what any archived dataset actually used; economic/
# holiday calendars only ever take a CSV path, both defaulted the same way).
LIVE_REPRODUCIBLE_ENRICHMENT = {"economic_calendar", "holiday_calendar", "volatility_forecast", "fractional_diff"}
NOT_LIVE_REPRODUCIBLE_ENRICHMENT = {"cross_asset", "swap_cost"}


class LiveFeatureBuilder:
    def __init__(self, symbol, primary_tf_min, context_tfs_min, regime_tf_min,
                 broker_spread_pips, enrichment_modules=None,
                 calendar_csv_path=None, holiday_csv_path=None,
                 fractional_diff_d=0.4, scratch_dir=None):
        self.symbol = symbol.upper()
        self.primary_tf = int(primary_tf_min)
        self.context_tfs = sorted(int(t) for t in (context_tfs_min or []))
        self.regime_tf = int(regime_tf_min)
        self.broker_spread_pips = broker_spread_pips
        self.decimal_spread = broker_spread_pips / 10000
        self.enrichment_modules = set(enrichment_modules or [])
        self.calendar_csv_path = calendar_csv_path or str(REPO_ROOT / "data" / "calendar" / "event_history.csv")
        self.holiday_csv_path = holiday_csv_path or str(REPO_ROOT / "data" / "calendar" / "example_holidays.csv")
        self.fractional_diff_d = fractional_diff_d

        self.scratch_dir = Path(scratch_dir) if scratch_dir else REPO_ROOT / "data" / "_live_scratch"
        self.features_dir = self.scratch_dir / "features"
        self.interim_dir = self.scratch_dir / "interim"

        self.context_token = "-".join(str(t) for t in self.context_tfs) + "m" if self.context_tfs else "0"
        self.regime_token = f"{self.regime_tf}m" if self.regime_tf else "0"

        all_tfs = sorted(set([self.primary_tf] + self.context_tfs + ([self.regime_tf] if self.regime_tf else [])))
        self._resampler = BaseResampler(self.symbol, timeframes=all_tfs)  # file paths unused -- only .resample_data()/.get_session() called

        unsupported = self.enrichment_modules - LIVE_REPRODUCIBLE_ENRICHMENT - NOT_LIVE_REPRODUCIBLE_ENRICHMENT
        if unsupported:
            print(f"[!] LiveFeatureBuilder: unrecognized enrichment module(s) {unsupported} -- ignored.")
        skipped = self.enrichment_modules & NOT_LIVE_REPRODUCIBLE_ENRICHMENT
        if skipped:
            print(f"[!] LiveFeatureBuilder: {skipped} were used at training time but can't be "
                  f"reproduced live (config not recoverable from records) -- those columns will be "
                  f"absent and filled with 0.0 by RegimeModelBank.predict()'s reindex step.")

    # ------------------------------------------------------------------
    # Scratch workspace -- always wiped and rebuilt fresh per call so a
    # stale prior run's files can never silently leak into this one.
    # ------------------------------------------------------------------
    def _reset_scratch(self):
        if self.scratch_dir.exists():
            shutil.rmtree(self.scratch_dir)
        self.features_dir.mkdir(parents=True, exist_ok=True)
        self.interim_dir.mkdir(parents=True, exist_ok=True)

    def _add_calendar_cols(self, df, tf_mins):
        df = df.copy()
        df["hour"] = df.index.hour
        df["day_of_week"] = df.index.dayofweek
        df["session"] = df["hour"].apply(self._resampler.get_session)
        return df

    # ------------------------------------------------------------------
    def build_from_m1(self, m1_df):
        """m1_df: DataFrame indexed by a sorted, tz-naive-UTC DatetimeIndex,
        columns open/high/low/close/tick_volume[/spread], most recent bar
        last. Needs >= DEFAULT_M1_BUFFER_BARS rows for every downstream
        rolling window to be past its warm-up.

        Returns (feature_row: pd.Series, close_price: float, bar_time: pd.Timestamp,
        regime_id: int | None) for the LAST bar in m1_df. Only the last bar
        is trustworthy -- everything earlier in the returned matrix (if you
        inspect the scratch files directly) still carries warm-up bias from
        the buffer's own start.
        """
        if len(m1_df) < DEFAULT_M1_BUFFER_BARS * 0.5:
            print(f"[!] LiveFeatureBuilder: only {len(m1_df)} M1 bars given, recommended >= "
                  f"{DEFAULT_M1_BUFFER_BARS} -- slower rolling windows (e.g. an 81m ema_200) "
                  f"may still be warm-up-biased in the returned row.")

        self._reset_scratch()

        # 1. Clean M1 buffer written to scratch (QFE's sub-candle block reads this directly).
        # Index renamed to 'time' regardless of what the caller named it -- every downstream
        # reader in this pipeline (index_col='time') expects that exact name, matching
        # DataAnalyser's own convention (final_df.index.name = 'time') in the batch path.
        m1_clean = m1_df.sort_index()
        m1_clean = m1_clean[~m1_clean.index.duplicated(keep="first")]
        m1_clean.index.name = "time"
        m1_clean.to_parquet(self.interim_dir / f"cleaned_{self.symbol}_M1.parquet")

        # 2. Resample to every needed timeframe + FeatureFactory indicators, per TF
        all_tfs = sorted(set([self.primary_tf] + self.context_tfs + ([self.regime_tf] if self.regime_tf else [])))
        factory = FeatureFactory(target_symbol=self.symbol)
        factory.test_spread = self.decimal_spread
        for tf in all_tfs:
            resampled = self._resampler.resample_data(m1_clean, tf)
            resampled = self._add_calendar_cols(resampled, tf)
            featured = factory.calculate_indicators(resampled).dropna()
            featured.to_parquet(self.features_dir / f"{self.symbol}_{tf}m.parquet")

        # 3. Multi-timeframe integration (writes into scratch interim/, isolated from any real run)
        integrator = DataIntegrator(self.symbol, primary_tf=f"{self.primary_tf}m",
                                     extra_tfs=[f"{t}m" for t in self.context_tfs],
                                     regime_tf=f"{self.regime_tf}m" if self.regime_tf else f"{self.primary_tf}m")
        integrator.input_dir = self.features_dir
        integrator.output_dir = self.interim_dir
        staging_name = integrator.integrate()
        if staging_name is None:
            raise RuntimeError("LiveFeatureBuilder: DataIntegrator produced no staging file.")
        staging_path = self.interim_dir / staging_name

        # 4. QFE microstructure enrichment (reads/writes staging_path + the M1 scratch file in place)
        qfe = QuantumFeatureEngineer(target_symbol=self.symbol, primary_tf=f"{self.primary_tf}m",
                                      context_tfs=[f"{t}m" for t in self.context_tfs],
                                      broker_spread=self.decimal_spread,
                                      context_token=self.context_token, regime_token=self.regime_token)
        qfe.interim_dir = self.interim_dir
        qfe.m1_path = self.interim_dir / f"cleaned_{self.symbol}_M1.parquet"
        qfe.enrich()

        df = pd.read_parquet(staging_path).sort_index()

        # 5. Live regime score for the last row (persisted GMM -- see DataRegimeTagger.fit_final_live_gmm)
        regime_id = None
        if self.regime_tf:
            regime_id = self._score_live_regime(m1_clean)
            if regime_id is not None:
                df["market_regime"] = regime_id  # every row same live score -- only the last row is used downstream

        # 6. Reproducible enrichment modules
        if "economic_calendar" in self.enrichment_modules:
            try:
                df = EconomicCalendarFeatures(target_symbol=self.symbol,
                                               calendar_csv_path=self.calendar_csv_path).enrich(df)
            except Exception as e:
                print(f"[!] Live economic_calendar enrichment failed (non-fatal): {e}")
        if "holiday_calendar" in self.enrichment_modules:
            try:
                df = HolidayCalendar(holiday_csv_path=self.holiday_csv_path).enrich(df)
            except Exception as e:
                print(f"[!] Live holiday_calendar enrichment failed (non-fatal): {e}")
        if "volatility_forecast" in self.enrichment_modules:
            df = VolatilityForecast().enrich(df)
        if "fractional_diff" in self.enrichment_modules:
            df = FractionalDifferentiation(d=self.fractional_diff_d).enrich(df)

        last_row = df.iloc[-1]
        close_price = float(last_row["close"])
        bar_time = df.index[-1]

        shielded = AdvancedAgnosticCleaner(target_symbol=self.symbol)._purge_leaking_features(df)
        feature_row = shielded.iloc[-1]

        return feature_row, close_price, bar_time, regime_id

    # ------------------------------------------------------------------
    def _score_live_regime(self, m1_clean):
        bundle_path = REPO_ROOT / "data" / "regime_models" / f"{self.symbol}_{self.regime_tf}m_live_gmm.joblib"
        if not bundle_path.exists():
            print(f"[!] No live GMM bundle at {bundle_path} -- run "
                  f"DataRegimeTagger(...).fit_final_live_gmm() once before live scoring. "
                  f"market_regime will be left unset (downstream reindex fills 0.0).")
            return None
        bundle = joblib.load(bundle_path)

        regime_resampled = self._resampler.resample_data(m1_clean, self.regime_tf)
        tagger = DataRegimeTagger(target_symbol=self.symbol, primary_tf=f"{self.primary_tf}m",
                                   regime_tf=f"{self.regime_tf}m")
        vectors = tagger._calculate_agnostic_vectors(regime_resampled)
        if vectors.empty:
            print("[!] Live regime scoring: not enough resampled history yet for the 4 macro "
                  "vectors' rolling windows (needs >=100 bars at the regime timeframe).")
            return None
        return DataRegimeTagger.score_live_regime(bundle, vectors.iloc[-1])
