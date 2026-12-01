import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

class DataRegimeTagger:
    def __init__(self, target_symbol, primary_tf, regime_tf, context_token="0",
                 n_regimes=6, min_warmup_years=2, refit_interval_years=1):
        """
        STANDALONE ADAPTIVE REGIME ENGINE (STAGING ALIGNED)
        ---------------------------------------------------
        Analyzes macro baseline volatility structures independently using an unsupervised
        Gaussian Mixture Model to stamp a clean 'market_regime' (0 to n_regimes-1) index
        onto the staging file.

        Walk-forward by construction: after an initial min_warmup_years in-sample fit
        (unavoidable -- there's no "past" data before the very start of the series), the
        GMM is refit every refit_interval_years using only data seen so far (expanding
        window) and applied forward to the next block. A bar's regime label never
        depends on data from after it, aside from the warm-up block itself.

        Cluster IDs are relabeled after every fit by ascending mean regime_vol_ratio, so
        "0" always means the calmest regime and "n_regimes-1" always means the most
        volatile one, consistently across refits -- otherwise GMM cluster indices are
        arbitrary per-fit and a regime ID wouldn't mean the same thing across windows.
        """
        self.symbol = target_symbol.upper()
        self.primary_tf = f"{str(primary_tf).replace('m', '')}m"
        self.regime_tf = f"{str(regime_tf).replace('m', '')}m"
        self.context_token = context_token
        self.n_regimes = n_regimes
        self.min_warmup_years = min_warmup_years
        self.refit_interval_years = refit_interval_years

        self.root = Path(__file__).resolve().parents[3]
        self.features_dir = self.root / "data" / "features"
        self.interim_dir = self.root / "data" / "interim"

    def _calculate_agnostic_vectors(self, df):
        """Calculates scale-invariant structural metrics to map all 6 regimes without price bias."""
        df = df.copy()
        df['returns'] = df['close'].pct_change()
        
        # 1. Volatility Multiplier Ratio (Short-term expansion vs long-term baseline)
        tr = pd.concat([(df['high'] - df['low']), 
                        (df['high'] - df['close'].shift(1)).abs(), 
                        (df['low'] - df['close'].shift(1)).abs()], axis=1).max(axis=1)
        atr_short = tr.rolling(5).mean()
        atr_long = tr.rolling(100).mean()
        df['regime_vol_ratio'] = atr_short / (atr_long + 1e-9)
        
        # 2. Directional Persistence (Autocorrelation tracking trend vs mean-reversion)
        df['regime_persistence'] = df['returns'].rolling(20).apply(lambda x: x.autocorr() if len(x) == 20 else 0, raw=False)
        
        # 3. Candlestick Noise (Total bar range compared to pure open-to-close displacement)
        body = (df['close'] - df['open']).abs()
        df['regime_candle_noise'] = (df['high'] - df['low']) / (body + 1e-9)
        
        # 4. Volume Momentum Variance (To capture institutional exhaustion signatures)
        df['regime_vol_momentum'] = df['tick_volume'].pct_change().rolling(14).std()
        
        return df[['regime_vol_ratio', 'regime_persistence', 'regime_candle_noise', 'regime_vol_momentum']].dropna()

    def _fit_scaler_gmm_rankmap(self, macro_vectors, feature_cols, train_mask):
        """Fits one scaler+GMM on train_mask rows only and derives the
        ascending-mean-regime_vol_ratio rank_map, without predicting
        anything yet -- the piece shared by both the historical walk-forward
        labeling path and the live "final fit" path below."""
        scaler = StandardScaler()
        scaled_train = scaler.fit_transform(macro_vectors.loc[train_mask, feature_cols])

        gmm = GaussianMixture(n_components=self.n_regimes, covariance_type='diag',
                               max_iter=250, random_state=42)
        gmm.fit(scaled_train)

        # Rank raw cluster IDs by mean regime_vol_ratio within the training window
        # (not the predict window -- the ranking itself must only use past data too).
        vol_by_cluster = pd.Series(
            scaler.inverse_transform(scaled_train)[:, feature_cols.index('regime_vol_ratio')],
            index=macro_vectors.loc[train_mask].index,
        ).groupby(gmm.predict(scaled_train)).mean()
        rank_map = {raw_id: rank for rank, raw_id in enumerate(vol_by_cluster.sort_values().index)}
        return scaler, gmm, rank_map

    def _fit_and_label(self, macro_vectors, feature_cols, train_mask, predict_mask):
        """Fits one GMM on train_mask rows only, predicts on predict_mask rows,
        and returns labels relabeled by ascending mean regime_vol_ratio so the
        IDs mean the same thing regardless of which window produced them."""
        scaler, gmm, rank_map = self._fit_scaler_gmm_rankmap(macro_vectors, feature_cols, train_mask)
        scaled_predict = scaler.transform(macro_vectors.loc[predict_mask, feature_cols])
        raw_labels = gmm.predict(scaled_predict)
        return np.array([rank_map.get(r, r) for r in raw_labels])

    def fit_final_live_gmm(self, out_path=None):
        """Fits ONE scaler+GMM on ALL available macro-timeframe history
        (not a walk-forward block) and persists it to disk -- the correct
        object for scoring LIVE bars going forward, as opposed to the
        walk-forward blocks apply_macro_regimes() uses to label historical
        rows (each of those only saw data available as of ITS time; a live
        bar today is chronologically after the entire archived dataset, so
        "trained on everything available so far" is the walk-forward-correct
        choice here too).

        The relabeling convention (rank by ascending mean regime_vol_ratio)
        is applied exactly as in apply_macro_regimes(), so regime IDs from
        this live fit mean the same thing (0=calmest ... n_regimes-1=most
        volatile) as the IDs the archived training_ready.csv's market_regime
        column used -- NOT because it's the identical fitted object (that
        was never persisted when the archived dataset was built, before this
        method existed), but because both fits are the same deterministic
        procedure applied to overlapping history, so their decision
        boundaries should be very close in practice. This is a documented
        approximation, not a bit-for-bit replay -- flagged clearly for
        whoever consumes the live regime score.

        Returns the path the bundle was saved to, or None if the macro
        reference file doesn't exist yet.
        """
        macro_file_name = f"{self.symbol}_{self.regime_tf}.parquet"
        macro_path = self.features_dir / macro_file_name
        if not macro_path.exists():
            print(f"      [!] Cannot fit a live GMM -- macro reference file missing at {macro_path.name}.")
            return None

        df_macro = pd.read_parquet(macro_path).sort_index()
        macro_vectors = self._calculate_agnostic_vectors(df_macro)
        feature_cols = ['regime_vol_ratio', 'regime_persistence', 'regime_candle_noise', 'regime_vol_momentum']
        train_mask = pd.Series(True, index=macro_vectors.index)

        scaler, gmm, rank_map = self._fit_scaler_gmm_rankmap(macro_vectors, feature_cols, train_mask)

        out_path = Path(out_path) if out_path else (self.root / "data" / "regime_models" /
                                                      f"{self.symbol}_{self.regime_tf}_live_gmm.joblib")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        import joblib
        joblib.dump({
            "scaler": scaler, "gmm": gmm, "rank_map": rank_map, "feature_cols": feature_cols,
            "symbol": self.symbol, "regime_tf": self.regime_tf, "n_regimes": self.n_regimes,
            "fitted_through": str(macro_vectors.index.max()),
            "fitted_at": pd.Timestamp.now().isoformat(),
        }, out_path)
        print(f"      [✔] Live GMM bundle fitted on {len(macro_vectors)} rows through "
              f"{macro_vectors.index.max()} -> {out_path}")
        return out_path

    @staticmethod
    def score_live_regime(live_gmm_bundle, vector_row):
        """vector_row: dict or Series with the 4 keys in
        live_gmm_bundle['feature_cols'] (regime_vol_ratio, regime_persistence,
        regime_candle_noise, regime_vol_momentum), computed the same way
        _calculate_agnostic_vectors does. Returns the relabeled regime ID
        (int, 0=calmest ... n_regimes-1=most volatile)."""
        feature_cols = live_gmm_bundle["feature_cols"]
        x = [[vector_row[c] for c in feature_cols]]
        scaled = live_gmm_bundle["scaler"].transform(x)
        raw_id = int(live_gmm_bundle["gmm"].predict(scaled)[0])
        return int(live_gmm_bundle["rank_map"].get(raw_id, raw_id))

    def apply_macro_regimes(self):
        """Fits a walk-forward GMM clustering layer using the macro timeframe
        baseline and broadcasts it downstream. See class docstring for the
        expanding-window / relabeling scheme used to avoid a whole-history leak."""
        macro_file_name = f"{self.symbol}_{self.regime_tf}.parquet"
        macro_path = self.features_dir / macro_file_name

        if not macro_path.exists():
            print(f"      [!] Skip Notification: Macro reference file missing at {macro_path.name}. Skipping regime engine.")
            return

        df_macro = pd.read_parquet(macro_path).sort_index()
        print(f"      [>] Categorizing structural states via walk-forward GMM matrix ({self.n_regimes} States) from {macro_file_name}...")

        macro_vectors = self._calculate_agnostic_vectors(df_macro)
        feature_cols = ['regime_vol_ratio', 'regime_persistence', 'regime_candle_noise', 'regime_vol_momentum']
        years = sorted(macro_vectors.index.year.unique())

        if len(years) <= self.min_warmup_years:
            # Not enough history yet for a genuine walk-forward split -- the only
            # option is a single in-sample fit. Documented, not silent.
            train_mask = pd.Series(True, index=macro_vectors.index)
            macro_vectors['market_regime'] = self._fit_and_label(macro_vectors, feature_cols, train_mask, train_mask)
            print(f"      [!] Only {len(years)} year(s) of history -- used a single in-sample fit "
                  f"(walk-forward needs > {self.min_warmup_years} years). Treat market_regime cautiously until more history accrues.")
        else:
            macro_vectors['market_regime'] = np.nan
            warmup_cutoff_year = years[0] + self.min_warmup_years

            # Warm-up block: fit-and-predict on itself once -- unavoidable, there is
            # no earlier data before the very start of the series.
            warmup_mask = macro_vectors.index.year < warmup_cutoff_year
            macro_vectors.loc[warmup_mask, 'market_regime'] = self._fit_and_label(
                macro_vectors, feature_cols, warmup_mask, warmup_mask
            )

            # Expanding-window walk-forward for every block after the warm-up.
            current_year = warmup_cutoff_year
            while current_year <= years[-1]:
                train_mask = macro_vectors.index.year < current_year
                predict_mask = (
                    (macro_vectors.index.year >= current_year)
                    & (macro_vectors.index.year < current_year + self.refit_interval_years)
                )
                if predict_mask.sum() > 0:
                    macro_vectors.loc[predict_mask, 'market_regime'] = self._fit_and_label(
                        macro_vectors, feature_cols, train_mask, predict_mask
                    )
                current_year += self.refit_interval_years

            macro_vectors['market_regime'] = macro_vectors['market_regime'].astype(int)
            print(f"      [>] Walk-forward regime fit complete: warm-up through {warmup_cutoff_year - 1}, "
                  f"refit every {self.refit_interval_years} year(s) after using only prior data.")

        if not self.interim_dir.exists():
            print(f"      [!] Discovery Failure: Staging directory data/interim does not exist.")
            return

        # Upgraded string search pattern to accurately query across our 4-slot structural token configurations
        search_pattern = f"{self.symbol}_{self.primary_tf}_{self.context_token}_*.parquet"
        matched_files = list(self.interim_dir.glob(search_pattern))

        if not matched_files:
            # Fallback search array check if custom intermediate files are staged directly
            search_pattern = f"{self.symbol}_{self.primary_tf}_*.parquet"
            matched_files = list(self.interim_dir.glob(search_pattern))

        if not matched_files:
            print(f"      [!] Skip Notification: No matched staging file found inside data/interim.")
            return

        staging_file = matched_files[0]
        print(f"      [>] Temporal synchronization: Broadcasting macro context down to staging file: {staging_file.name}...")

        try:
            df_target = pd.read_parquet(staging_file)

            if 'market_regime' in df_target.columns:
                print(f"      [.] Notification: 'market_regime' column already exists in {staging_file.name}. Skipping write pass.")
                return

            regime_broadcast = macro_vectors['market_regime'].reindex(df_target.index, method='ffill')
            df_target['market_regime'] = regime_broadcast.ffill().bfill().astype(int)

            df_target.to_parquet(staging_file)
            print(f"      [✔] Matrix Stamped Successfully ➔ data/interim/{staging_file.name}")
        except Exception as e:
            print(f"      [!] Error: Failed to stamp regime onto file {staging_file.name}: {e}")

if __name__ == "__main__":
    pass