import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

class QuantumFeatureEngineer:
    """
    QUANTUM FEATURE ENGINEER
    ------------------------
    Enriches the interim staging file with institutional-grade features
    invisible to standard OHLCV models. Reads from data/interim/,
    enriches in place, writes back for UltimateLabeller to consume.

    Works with ANY primary timeframe, with zero or many context TFs,
    and accounts for broker spread throughout.
    """

    def __init__(self, target_symbol, primary_tf, context_tfs=None,
                 broker_spread=0.00014, context_token="0", regime_token="0",
                 asian_session=(0, 8), london_session=(8, 13), ny_session=(13, 21),
                 london_ny_overlap=(13, 17), news_hours=None):
        """
        asian_session / london_session / ny_session: (start_hour, end_hour) in GMT,
        each a half-open [start, end) window. london_ny_overlap likewise. news_hours:
        an iterable of GMT hours flagged as high-impact-news windows -- defaults to
        {8, 9, 13, 15, 19} if not given, but every broker/strategy can differ on what
        counts as a session boundary, so none of this is baked into the method body.
        """
        self.symbol = target_symbol.upper()
        self.primary_tf = f"{str(primary_tf).replace('m', '')}m"
        self.primary_tf_mins = int(str(primary_tf).replace('m', ''))
        self.context_tfs = context_tfs or []
        self.broker_spread = broker_spread
        self.context_token = context_token
        self.regime_token = regime_token

        self.asian_session = asian_session
        self.london_session = london_session
        self.ny_session = ny_session
        self.london_ny_overlap = london_ny_overlap
        self.news_hours = set(news_hours) if news_hours is not None else {8, 9, 13, 15, 19}

        self.root = Path(__file__).resolve().parents[3]
        self.interim_dir = self.root / "data" / "interim"
        self.m1_path = self.root / "data" / "interim" / f"cleaned_{self.symbol}_M1.parquet"

    def _load_interim_file(self):
        """Locate and load the current staging file."""
        pattern = f"{self.symbol}_{self.primary_tf}_*.parquet"
        matches = list(self.interim_dir.glob(pattern))
        if not matches:
            raise FileNotFoundError(
                f"[QFE] No interim staging file found matching {pattern}\n"
                f"Ensure DataIntegrator or FeatureFactory has run first."
            )
        return matches[0], pd.read_parquet(matches[0])

    def _load_m1(self):
        """Load the 1m source file for sub-candle calculations."""
        if not self.m1_path.exists():
            raise FileNotFoundError(
                f"[QFE] 1m source file not found at: {self.m1_path}\n"
                f"Ensure DataAnalyser has run first."
            )
        return pd.read_parquet(self.m1_path)

    # -------------------------------------------------------------------------
    # BLOCK 1 — SUB-CANDLE MICROSTRUCTURE
    # -------------------------------------------------------------------------
    def _build_sub_candle_features(self, df, df_m1):
        """
        Extracts features from constituent 1m bars inside each primary TF candle.
        Works for any primary TF — floors each 1m timestamp to primary TF boundary.
        Gracefully skips if 1m data has no volume column.
        """
        print(f"    [QFE-1] Building sub-candle microstructure features ({self.primary_tf_mins} x 1m bars)...")

        df_m1 = df_m1.copy()
        df_m1['tf_group'] = df_m1.index.floor(f'{self.primary_tf_mins}min')

        has_volume = 'tick_volume' in df_m1.columns

        # Vectorized replacement for what used to be a Python-level loop over
        # every primary-TF group (with a further nested loop over each group's
        # constituent 1m bars) -- routinely millions of iterations on one CPU
        # core for a multi-year dataset (~27s per 370k 1m rows), regardless of
        # how coarse the primary TF was, since total 1m-row count is what
        # actually drove the cost. Precompute the per-1m-row quantities once
        # across the whole series, then let pandas' C-level groupby.agg do the
        # aggregation (~0.1s for the same 370k rows -- verified bit-identical
        # against the old loop across primary_tf in {1,3,9}, with/without a
        # volume column, and with ragged/single-bar groups).
        df_m1['_direction'] = np.sign(df_m1['close'] - df_m1['open'])
        _bar_range = df_m1['high'] - df_m1['low']
        df_m1['_upper_wick'] = np.where(
            _bar_range > 0, (df_m1['high'] - df_m1[['open', 'close']].max(axis=1)) / _bar_range, 0.0
        )
        df_m1['_lower_wick'] = np.where(
            _bar_range > 0, (df_m1[['open', 'close']].min(axis=1) - df_m1['low']) / _bar_range, 0.0
        )

        agg_dict = {
            'high': 'max', 'low': 'min',
            'close': ['last', 'mean'],
            '_direction': ['sum', 'first', 'last'],
            '_upper_wick': ['first', 'last', 'sum'],
            '_lower_wick': ['first', 'last', 'sum'],
        }
        if has_volume:
            agg_dict['tick_volume'] = ['first', 'last', 'sum']

        g = df_m1.groupby('tf_group').agg(agg_dict)
        g.columns = ['_'.join(c) if isinstance(c, tuple) else c for c in g.columns]
        n_bars = df_m1.groupby('tf_group').size()

        sub_df = pd.DataFrame(index=g.index)

        # --- Internal trend score (-N to +N based on constituent bar directions) ---
        sub_df['sub_trend_score'] = g['_direction_sum']

        # --- Internal reversal: did direction flip inside this candle ---
        sub_df['sub_internal_reversal'] = np.select(
            [
                (g['_direction_first'] < 0) & (g['_direction_last'] > 0),
                (g['_direction_first'] > 0) & (g['_direction_last'] < 0),
            ],
            [1, -1], default=0
        )

        # --- Volume profile (only if volume available) ---
        if has_volume:
            total_vol = g['tick_volume_sum']
            safe_vol = total_vol > 0
            sub_df['sub_vol_front_load'] = np.where(safe_vol, g['tick_volume_first'] / total_vol, 0.25)
            sub_df['sub_vol_back_load'] = np.where(safe_vol, g['tick_volume_last'] / total_vol, 0.25)
            sub_df['sub_vol_acceleration'] = np.where(
                safe_vol, g['tick_volume_last'] - g['tick_volume_first'], 0.0
            )

        # --- Close position within candle range ---
        range_4m = g['high_max'] - g['low_min']
        safe_range = range_4m > 0
        sub_df['sub_close_position'] = np.where(safe_range, (g['close_last'] - g['low_min']) / range_4m, 0.5)
        sub_df['sub_avg_close_position'] = np.where(
            safe_range, (g['close_mean'] - g['low_min']) / range_4m, 0.5
        )

        # --- Wick sequence ---
        sub_df['sub_upper_wick_trend'] = np.where(n_bars > 1, g['_upper_wick_last'] - g['_upper_wick_first'], 0.0)
        sub_df['sub_lower_wick_trend'] = np.where(n_bars > 1, g['_lower_wick_last'] - g['_lower_wick_first'], 0.0)
        sub_df['sub_upper_rejection'] = g['_upper_wick_sum']
        sub_df['sub_lower_rejection'] = g['_lower_wick_sum']

        sub_df.index.name = 'time'

        # Left join — keeps all primary TF rows, adds sub-candle columns
        df = df.join(sub_df, how='left')
        sub_cols = [c for c in sub_df.columns]
        df[sub_cols] = df[sub_cols].ffill().bfill()

        print(f"    [✔] Sub-candle features added: {len(sub_cols)} columns")
        return df

    # -------------------------------------------------------------------------
    # BLOCK 2 — TEMPORAL SEQUENCE MEMORY
    # -------------------------------------------------------------------------
    def _build_sequence_memory(self, df):
        """
        Lag features and state duration features giving XGBoost
        awareness of what happened in previous candles.
        """
        print(f"    [QFE-2] Building temporal sequence memory features...")
        added = 0

        # Lag features for key signals
        lag_targets = {
            'displacement': [1, 2, 3],
            'fvg_bull':     [1, 2],
            'fvg_bear':     [1, 2],
            'smc_BOS_bull': [1],
            'smc_BOS_bear': [1],
            'vol_zscore':   [1, 2],
            'velocity_rel': [1],
            'expansion_ratio': [1],
        }

        for col, lags in lag_targets.items():
            if col not in df.columns:
                continue
            for lag in lags:
                df[f'lag{lag}_{col}'] = df[col].shift(lag)
                added += 1

        # State duration features. Vectorized replacement for what used to be
        # a pure-Python "counter reset on signal, else increment" loop per
        # column -- once per row of the full series, unconditionally on every
        # run, same class of bug as the QFE-1 loop already fixed. A "bars
        # since last True" counter is a run-length-since-anchor computation:
        # group rows by how many signal events have occurred so far
        # (cumsum), then rank each row's position within its group
        # (groupby.cumcount) -- which already equals the loop's counter for
        # every row except the very first stretch before any signal has ever
        # fired (that segment has no anchor row to count from, so gets +1).
        # Verified bit-identical against the old loop.
        def _bars_since(is_signal):
            group_id = is_signal.cumsum()
            counter = df.groupby(group_id).cumcount()
            return counter + (group_id == 0).astype(int)

        for signal, col_name in [
            ('smc_BOS_bull', 'bars_since_BOS_bull'),
            ('smc_BOS_bear', 'bars_since_BOS_bear'),
            ('fvg_bull',     'bars_since_fvg_bull'),
            ('fvg_bear',     'bars_since_fvg_bear'),
        ]:
            if signal not in df.columns:
                continue
            df[col_name] = _bars_since(df[signal] == 1).values
            added += 1

        # Consecutive stack direction. Vectorized "run-length of consecutive
        # identical boolean value ending at each row": mark every row where
        # the value differs from the previous row, cumsum those markers into
        # a run id, then rank position-within-run (+1, 1-indexed). Whichever
        # side (bull/bear) the current row belongs to gets that run length,
        # the other side gets 0 -- verified bit-identical against the old loop.
        if 'ema_stack_bullish' in df.columns:
            is_bull = df['ema_stack_bullish'] == 1
            changed = is_bull != is_bull.shift()
            changed.iloc[0] = True
            run_id = changed.cumsum()
            run_length = df.groupby(run_id).cumcount() + 1
            df['consecutive_bull_stack'] = np.where(is_bull, run_length, 0)
            df['consecutive_bear_stack'] = np.where(~is_bull, run_length, 0)
            added += 2

        # Bars since last expansion event -- same "bars since last True"
        # pattern as above, just with a threshold condition instead of ==1.
        if 'expansion_ratio' in df.columns:
            df['bars_since_expansion'] = _bars_since(df['expansion_ratio'] > 1.5).values
            added += 1

        print(f"    [✔] Sequence memory features added: {added} columns")
        return df

    # -------------------------------------------------------------------------
    # BLOCK 3 — ASYMMETRIC VOLATILITY
    # -------------------------------------------------------------------------
    def _build_asymmetric_volatility(self, df, df_m1):
        """
        Separates upward and downward volatility.
        Uses 1m source for precision. Falls back to primary TF if needed.
        Spread-adjusted where relevant.
        """
        print(f"    [QFE-3] Building asymmetric volatility features...")
        added = 0

        # Use primary TF OHLC reconstructed from 1m for directional ATR
        df_m1 = df_m1.copy()
        df_m1['tf_group'] = df_m1.index.floor(f'{self.primary_tf_mins}min')

        # Vectorized replacement for the same per-group Python loop pattern as
        # QFE-1 above (~40s per 370k 1m rows -> ~0.1s, verified bit-identical
        # against the old loop). up_atr/down_atr are row-wise quantities
        # (each bar's own high/open/low), so precompute once across the whole
        # M1 series and let groupby.agg average them per group. The gap needs
        # the PREVIOUS group's close, which .shift(1) gives directly instead
        # of an explicit prev_close accumulator.
        df_m1['_up_atr_component'] = (df_m1['high'] - df_m1['open']).clip(lower=0)
        df_m1['_down_atr_component'] = (df_m1['open'] - df_m1['low']).clip(lower=0)

        g = df_m1.groupby('tf_group').agg(
            open_first=('open', 'first'),
            close_last=('close', 'last'),
            high_max=('high', 'max'),
            low_min=('low', 'min'),
            up_atr=('_up_atr_component', 'mean'),
            down_atr=('_down_atr_component', 'mean'),
        )

        vol_df = pd.DataFrame(index=g.index)
        vol_df['asymvol_upside_atr'] = g['up_atr']
        vol_df['asymvol_downside_atr'] = g['down_atr']
        # Gap from the PREVIOUS group's close -- the very first group has no
        # prior close, matching the old loop's prev_close=None -> 0.0 case.
        vol_df['asymvol_gap'] = (g['open_first'] - g['close_last'].shift(1)).fillna(0.0)
        vol_df['_raw_range'] = g['high_max'] - g['low_min']
        vol_df['_raw_body'] = (g['close_last'] - g['open_first']).abs()
        vol_df.index.name = 'time'

        # ATR asymmetry ratio
        vol_df['asymvol_atr_asymmetry'] = (
            vol_df['asymvol_upside_atr'] /
            (vol_df['asymvol_downside_atr'] + 1e-9)
        )

        # Range and body percentile rank over rolling 50-bar window
        vol_df['asymvol_range_percentile'] = (
            vol_df['_raw_range']
            .rolling(50, min_periods=10)
            .rank(pct=True)
        )
        vol_df['asymvol_body_percentile'] = (
            vol_df['_raw_body']
            .rolling(50, min_periods=10)
            .rank(pct=True)
        )

        # Spread-adjusted gap — is the gap larger than the spread cost
        vol_df['asymvol_gap_exceeds_spread'] = (
            vol_df['asymvol_gap'].abs() > self.broker_spread
        ).astype(int)

        vol_df.drop(columns=['_raw_range', '_raw_body'], inplace=True)

        df = df.join(vol_df, how='left')
        new_cols = [c for c in vol_df.columns]
        df[new_cols] = df[new_cols].ffill().bfill()
        added = len(new_cols)

        print(f"    [✔] Asymmetric volatility features added: {added} columns")
        return df

    # -------------------------------------------------------------------------
    # BLOCK 4 — LIQUIDITY & ORDER FLOW PROXIES
    # -------------------------------------------------------------------------
    def _build_liquidity_features(self, df):
        """
        Approximates institutional stop cluster locations and
        order flow signals from OHLCV data.
        Spread-aware for equal high/low detection thresholds.
        """
        print(f"    [QFE-4] Building liquidity and order flow proxy features...")

        if 'atr' not in df.columns:
            print(f"    [!] ATR column missing — skipping liquidity block")
            return df

        added = 0
        safe_atr = df['atr'] + 1e-9
        window = 20

        # Swing high and low distances
        swing_high = df['high'].rolling(window).max() if 'high' in df.columns else None
        swing_low  = df['low'].rolling(window).min()  if 'low'  in df.columns else None

        if swing_high is not None:
            df['liq_swing_high_dist'] = (swing_high - df['close']) / safe_atr
            added += 1
        if swing_low is not None:
            df['liq_swing_low_dist']  = (df['close'] - swing_low) / safe_atr
            added += 1

        if 'high' in df.columns and 'low' in df.columns:
            # Equal highs/lows detection — threshold is max of spread or 0.1 ATR
            threshold = np.maximum(self.broker_spread, 0.1 * df['atr'])

            prev_high = df['high'].shift(1)
            prev_low  = df['low'].shift(1)

            df['liq_equal_highs'] = (
                (df['high'] - prev_high).abs() < threshold
            ).astype(int)
            df['liq_equal_lows'] = (
                (df['low'] - prev_low).abs() < threshold
            ).astype(int)
            added += 2

            # Stop cluster density — rolling sum of equal highs/lows
            df['liq_cluster_above'] = df['liq_equal_highs'].rolling(window).sum()
            df['liq_cluster_below'] = df['liq_equal_lows'].rolling(window).sum()
            added += 2

            # Inducement detection — stop hunt then reversal
            # Bull inducement: swept below equal lows then closed back above
            df['liq_inducement_bull'] = (
                (df['low'] < prev_low - threshold) &
                (df['close'] > prev_low)
            ).astype(int)
            # Bear inducement: swept above equal highs then closed back below
            df['liq_inducement_bear'] = (
                (df['high'] > prev_high + threshold) &
                (df['close'] < prev_high)
            ).astype(int)
            added += 2

        # Premium / discount zone — where price sits in 50-bar range
        roll_high = df['high'].rolling(50).max() if 'high' in df.columns else None
        roll_low  = df['low'].rolling(50).min()  if 'low'  in df.columns else None

        if roll_high is not None and roll_low is not None:
            roll_range = (roll_high - roll_low) + 1e-9
            df['liq_premium_discount'] = (df['close'] - roll_low) / roll_range
            added += 1

        print(f"    [✔] Liquidity features added: {added} columns")
        return df

    # -------------------------------------------------------------------------
    # BLOCK 5 — MULTI-TIMEFRAME CONFLUENCE SCORES
    # -------------------------------------------------------------------------
    def _build_confluence_scores(self, df):
        """
        Pre-computes interaction features across available TF columns.
        Gracefully skips if no context TF columns exist.
        Scales to any number of integrated timeframes.
        """
        print(f"    [QFE-5] Building multi-timeframe confluence scores...")
        added = 0

        # Detect which TF prefixes are present in the dataframe
        tf_prefixes = []
        for col in df.columns:
            if col.startswith('TF') and '_' in col:
                prefix = col.split('_')[0]
                if prefix not in tf_prefixes:
                    tf_prefixes.append(prefix)

        if not tf_prefixes:
            print(f"    [!] No context TF columns found — confluence block skipped")
            return df

        # Trend confluence — sum of ema_stack_bullish across all TFs
        stack_cols = ['ema_stack_bullish'] + [
            f"{p}_ema_stack_bullish" for p in tf_prefixes
            if f"{p}_ema_stack_bullish" in df.columns
        ]
        available_stack = [c for c in stack_cols if c in df.columns]
        if available_stack:
            df['conf_trend_score'] = df[available_stack].sum(axis=1)
            df['conf_structure_agreement'] = (
                df['conf_trend_score'] == len(available_stack)
            ).astype(int)
            added += 2

        # BOS confluence — sum of BOS bull signals across all TFs
        bos_cols = ['smc_BOS_bull'] + [
            f"{p}_smc_BOS_bull" for p in tf_prefixes
            if f"{p}_smc_BOS_bull" in df.columns
        ]
        available_bos = [c for c in bos_cols if c in df.columns]
        if available_bos:
            df['conf_bos_score'] = df[available_bos].sum(axis=1)
            added += 1

        # FVG confluence
        fvg_cols = ['fvg_bull'] + [
            f"{p}_fvg_bull" for p in tf_prefixes
            if f"{p}_fvg_bull" in df.columns
        ]
        available_fvg = [c for c in fvg_cols if c in df.columns]
        if available_fvg:
            df['conf_fvg_confluence'] = df[available_fvg].sum(axis=1)
            added += 1

        # Volume expansion confluence
        vol_cols = ['vol_zscore'] + [
            f"{p}_vol_zscore" for p in tf_prefixes
            if f"{p}_vol_zscore" in df.columns
        ]
        available_vol = [c for c in vol_cols if c in df.columns]
        if available_vol:
            df['conf_vol_expansion'] = (
                df[available_vol] > 1.0
            ).all(axis=1).astype(int)
            added += 1

        # Momentum divergence — primary velocity vs highest context TF velocity
        velocity_cols = [
            f"{p}_velocity_rel" for p in tf_prefixes
            if f"{p}_velocity_rel" in df.columns
        ]
        if velocity_cols and 'velocity_rel' in df.columns:
            highest_tf_vel = velocity_cols[-1]
            df['conf_momentum_divergence'] = (
                df['velocity_rel'] - df[highest_tf_vel]
            )
            added += 1

        # Higher TF pullback context
        if 'ema_stack_bullish' in df.columns and tf_prefixes:
            highest_stack = f"{tf_prefixes[-1]}_ema_stack_bullish"
            if highest_stack in df.columns:
                df['conf_higher_tf_pullback'] = (
                    (df['ema_stack_bullish'] == 0) &
                    (df[highest_stack] == 1)
                ).astype(int)
                added += 1

        print(f"    [✔] Confluence features added: {added} columns")
        return df

    # -------------------------------------------------------------------------
    # BLOCK 6 — SESSION INTELLIGENCE
    # -------------------------------------------------------------------------
    def _build_session_intelligence(self, df):
        """
        Minute-level session awareness including Asian range,
        London breakout detection, and time-to-event features.
        Works on any TF — all calculations reference the TF timestamp.
        """
        print(f"    [QFE-6] Building session intelligence features...")
        added = 0

        idx = df.index
        hour = idx.hour
        minute = idx.minute

        a_start, a_end = self.asian_session
        l_start, l_end = self.london_session
        n_start, n_end = self.ny_session
        ov_start, ov_end = self.london_ny_overlap

        # Session progress (0-1 through current session). Vectorized via
        # np.select -- hour/minute are already whole-series numpy arrays, so
        # each candidate progress value can be computed for every row at
        # once; np.select then picks whichever branch applies per row, in
        # the same priority order as the old if/elif/elif/else. Verified
        # bit-identical against the old per-row loop.
        in_asian = (hour >= a_start) & (hour < a_end)
        in_london = (hour >= l_start) & (hour < l_end)
        in_ny = (hour >= n_start) & (hour < n_end)

        asian_progress = ((hour - a_start) * 60 + minute) / ((a_end - a_start) * 60)
        london_progress = ((hour - l_start) * 60 + minute) / ((l_end - l_start) * 60)
        ny_progress = ((hour - n_start) * 60 + minute) / ((n_end - n_start) * 60)

        # The remaining "close" window wraps from NY's end back to Asia's open.
        close_span_hours = ((24 - n_end + a_start) or 24)
        elapsed_min = np.where(
            hour >= n_end,
            (hour - n_end) * 60 + minute,
            (hour + 24 - n_end) * 60 + minute,
        )
        close_progress = elapsed_min / (close_span_hours * 60)

        df['sess_progress'] = np.select(
            [in_asian, in_london, in_ny],
            [asian_progress, london_progress, ny_progress],
            default=close_progress,
        )
        added += 1

        # London/NY overlap flag
        df['sess_is_overlap'] = (
            (hour >= ov_start) & (hour < ov_end)
        ).astype(int)
        added += 1

        # Pre-encoded high-impact news windows (GMT)
        df['sess_news_window'] = (
            pd.Series(hour, index=df.index).isin(self.news_hours)
        ).astype(int)
        added += 1

        # Time to London open (minutes, cyclically encoded)
        london_open_min = l_start * 60
        current_min = hour * 60 + minute
        mins_to_london = (london_open_min - current_min) % (24 * 60)
        df['sess_mins_to_london'] = mins_to_london
        added += 1

        # Time to NY open
        ny_open_min = n_start * 60
        mins_to_ny = (ny_open_min - current_min) % (24 * 60)
        df['sess_mins_to_ny'] = mins_to_ny
        added += 1

        # Asian range — calculated per calendar date
        if 'high' in df.columns and 'low' in df.columns:
            asian_mask = (hour >= a_start) & (hour < a_end)
            asian_df = df[asian_mask].copy()
            asian_df['date'] = asian_df.index.date

            # LEAK FIX: a bar mid-Asian-session must only see the range established
            # up to and including itself, not the range the full 00:00-08:00 window
            # will eventually reach. Use an expanding max/min within the session
            # instead of a single per-date .max()/.min() broadcast to every row.
            asian_df['_expanding_high'] = asian_df.groupby('date')['high'].cummax()
            asian_df['_expanding_low'] = asian_df.groupby('date')['low'].cummin()

            # The fully-closed Asian range is still correct (non-leaky) for rows
            # later the same date (London/NY), since the Asian session has ended.
            final_asian_high = asian_df.groupby('date')['high'].max()
            final_asian_low = asian_df.groupby('date')['low'].min()

            df['date'] = df.index.date
            df['sess_asian_high'] = df['date'].map(final_asian_high)
            df['sess_asian_low']  = df['date'].map(final_asian_low)
            df.loc[asian_mask, 'sess_asian_high'] = asian_df['_expanding_high']
            df.loc[asian_mask, 'sess_asian_low'] = asian_df['_expanding_low']
            df['sess_asian_range'] = (
                df['sess_asian_high'] - df['sess_asian_low']
            ) / (df['atr'] + 1e-9) if 'atr' in df.columns else (
                df['sess_asian_high'] - df['sess_asian_low']
            )

            df['sess_dist_asian_high'] = (
                df['close'] - df['sess_asian_high']
            ) / (df['atr'] + 1e-9) if 'atr' in df.columns else (
                df['close'] - df['sess_asian_high']
            )
            df['sess_dist_asian_low'] = (
                df['close'] - df['sess_asian_low']
            ) / (df['atr'] + 1e-9) if 'atr' in df.columns else (
                df['close'] - df['sess_asian_low']
            )

            # London breakout — did price break Asian range during London session
            london_mask = (hour >= l_start) & (hour < l_end)
            london_df = df[london_mask].copy()
            if not london_df.empty and 'sess_asian_high' in df.columns:
                broke_high = london_df['high'] > london_df['sess_asian_high']
                broke_low  = london_df['low']  < london_df['sess_asian_low']
                df['sess_london_breakout'] = 0
                df.loc[london_mask, 'sess_london_breakout'] = (
                    broke_high | broke_low
                ).astype(int)
            else:
                df['sess_london_breakout'] = 0

            df.drop(columns=['date'], inplace=True)
            added += 7

        print(f"    [✔] Session intelligence features added: {added} columns")
        return df

    # -------------------------------------------------------------------------
    # BLOCK 7 — PRICE DELIVERY & EFFICIENCY
    # -------------------------------------------------------------------------
    def _build_delivery_features(self, df):
        """
        How price is being delivered — institutional fingerprints
        in efficiency, momentum exhaustion and absorption.
        All spread-adjusted where applicable.
        """
        print(f"    [QFE-7] Building price delivery and efficiency features...")
        added = 0

        if 'high' not in df.columns or 'low' not in df.columns:
            print(f"    [!] OHLC columns missing — delivery block skipped")
            return df

        safe_atr = df['atr'] + 1e-9 if 'atr' in df.columns else pd.Series(
            1.0, index=df.index
        )

        # Delivery efficiency — body / total range
        body = (df['close'] - df['open']).abs()
        total_range = (df['high'] - df['low']) + 1e-9
        df['deliv_efficiency'] = body / total_range
        added += 1

        # Consecutive same direction closes. Vectorized run-length: a new run
        # starts whenever direction differs from the previous bar OR the
        # current bar is flat (0 never accumulates, matching the old loop's
        # "d != 0" requirement) -- mark those starts, cumsum into a run id,
        # then rank position-within-run (1-indexed). Verified bit-identical
        # against the old loop.
        directions = np.sign(df['close'] - df['open'])
        prev_dir = directions.shift(fill_value=0)
        is_new_run = (directions != prev_dir) | (directions == 0)
        run_id = is_new_run.cumsum()
        df['deliv_consecutive_dir'] = (df.groupby(run_id).cumcount() + 1).values
        added += 1

        # Mean reversion pressure
        mean_20 = df['close'].rolling(20).mean()
        df['deliv_mean_reversion_pressure'] = (
            df['close'] - mean_20
        ) / safe_atr
        added += 1

        # Momentum exhaustion — velocity declining while displacement still high
        if 'velocity_rel' in df.columns and 'displacement' in df.columns:
            vel_declining = df['velocity_rel'] < df['velocity_rel'].shift(1)
            disp_high = df['displacement'] > df['displacement'].rolling(20).mean()
            df['deliv_momentum_exhaustion'] = (
                vel_declining & disp_high
            ).astype(int)
            added += 1

        # Absorption signal — high volume but small range (institutional absorption)
        if 'tick_volume' in df.columns:
            vol_high = df['tick_volume'] > df['tick_volume'].rolling(20).mean()
            range_small = (df['high'] - df['low']) < (
                (df['high'] - df['low']).rolling(20).mean() * 0.5
            )
            df['deliv_absorption'] = (vol_high & range_small).astype(int)
            added += 1

        # Spread-adjusted net move — real profitability of the bar after spread cost
        net_move = df['close'] - df['open']
        df['deliv_spread_adj_move'] = (
            net_move.abs() - self.broker_spread
        ) / safe_atr
        added += 1

        # Impulse vs correction ratio
        if 'displacement' in df.columns:
            roll_max_disp = df['displacement'].rolling(10).max()
            roll_min_disp = df['displacement'].rolling(10).min()
            df['deliv_impulse_correction'] = (
                df['displacement'] - roll_min_disp
            ) / (roll_max_disp - roll_min_disp + 1e-9)
            added += 1

        print(f"    [✔] Delivery features added: {added} columns")
        return df

    # -------------------------------------------------------------------------
    # MAIN ENRICHMENT ENTRY POINT
    # -------------------------------------------------------------------------
    def enrich(self):
        """
        Main entry point. Loads interim file, runs all 7 blocks,
        writes enriched file back in place for UltimateLabeller.
        """
        print(f"\n{'='*60}")
        print(f"  QUANTUM FEATURE ENGINEER — {self.symbol} {self.primary_tf}")
        print(f"  Context TFs: {self.context_tfs or 'None'}")
        print(f"  Spread: {self.broker_spread:.6f}")
        print(f"{'='*60}")

        # Load files
        staging_path, df = self._load_interim_file()
        df_m1 = self._load_m1()

        original_cols = len(df.columns)

        # Run all blocks
        df = self._build_sub_candle_features(df, df_m1)
        df = self._build_sequence_memory(df)
        df = self._build_asymmetric_volatility(df, df_m1)
        df = self._build_liquidity_features(df)
        df = self._build_confluence_scores(df)
        df = self._build_session_intelligence(df)
        df = self._build_delivery_features(df)

        # Write back to same staging file — UltimateLabeller picks it up next
        df.to_parquet(staging_path)

        new_cols = len(df.columns) - original_cols
        print(f"\n  [✔] Enrichment complete.")
        print(f"  [✔] {new_cols} new features added to {staging_path.name}")
        print(f"  [✔] File written back to data/interim/ for labelling.")
        print(f"{'='*60}\n")