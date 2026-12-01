from pathlib import Path

import pandas as pd


class CrossAssetContext:
    """
    Adds relative-strength / correlation features against OTHER symbols already
    run through this same pipeline -- the realistic substitute for institutional
    cross-asset feeds (DXY, yield spreads) when the only data actually available
    is more of your own MT5 exports.

    Fully agnostic: which symbols count as "context" is a plain list the caller
    supplies (from whichever other symbols they've resampled through NADIR),
    nothing about currency identity is hardcoded or assumed. Alignment is
    forward-fill only (never backward), so a context symbol's bar can never
    leak information from after the primary bar it's being joined onto.
    """

    def __init__(self, target_symbol, primary_tf, context_symbols, resampled_dir=None, corr_window=50, library_root=None):
        self.symbol = target_symbol.upper()
        self.primary_tf = f"{str(primary_tf).replace('m', '')}m"
        self.context_symbols = [s.upper() for s in context_symbols if s.upper() != self.symbol]
        self.corr_window = corr_window

        self.root = Path(__file__).resolve().parents[3]
        self.resampled_dir = Path(resampled_dir) if resampled_dir else self.root / "data" / "resampled"

        # NADIR only ever resamples the ONE symbol selected for the current
        # run -- self.resampled_dir will never actually contain a different
        # symbol's data, regardless of what's typed at the context-symbols
        # prompt. The Data Library's raw/ export (every symbol NADIR has
        # ever been pointed at) is the only place a comparison symbol's
        # price history can realistically come from.
        if library_root is None:
            from utils.local_settings import find_data_library_root
            library_root = find_data_library_root(self.root)
        self.library_root = Path(library_root) if library_root else None

    def _load_context_closes(self, context_symbol):
        # 1. Fast path: already resampled locally this run (e.g. the context
        # symbol happens to also be this run's own primary symbol at a
        # different token, or a local file was placed there manually).
        path = self.resampled_dir / f"{context_symbol}_{self.primary_tf}.parquet"
        if path.exists():
            ctx = pd.read_parquet(path)
            if 'close' in ctx.columns:
                return ctx['close'].sort_index()

        # 2. Fall back to the Data Library's raw export for this symbol,
        # cleaned and resampled to the primary timeframe on the fly. Category
        # (majors/metals/crypto/...) isn't assumed -- search across all of them.
        if not self.library_root:
            return None
        # Skip the daily price caches that share these folders -- only a real
        # MT5 bar export can be resampled to the primary timeframe.
        from data_manager.data_analyser import clean_raw_mt5_export, is_intraday_mt5_export
        raw_matches = sorted(p for p in self.library_root.glob(f"raw/*/{context_symbol}/*.csv")
                             if is_intraday_mt5_export(p))
        if not raw_matches:
            return None

        try:
            m1 = clean_raw_mt5_export(raw_matches[0])
        except Exception:
            return None
        if 'close' not in m1.columns:
            return None

        # Same resample convention as BaseResampler.resample_data(), so bar
        # boundaries line up with how the primary symbol's series was built.
        tf_mins = int(self.primary_tf.replace('m', ''))
        resampled = m1['close'].resample(
            f"{tf_mins}min", origin='start_day', label='right', closed='right'
        ).last().dropna()
        return resampled.sort_index()

    def enrich(self, df):
        if 'close' not in df.columns:
            raise ValueError("[Cross-Asset Context] Primary dataset has no 'close' column to compare against.")

        primary_returns = df['close'].pct_change()
        added = 0

        for context_symbol in self.context_symbols:
            context_close = self._load_context_closes(context_symbol)
            if context_close is None:
                print(f"    [!] Skip: no raw data for '{context_symbol}' found in the Data Library "
                      f"(checked raw/*/{context_symbol}/) -- add its raw export there first.")
                continue

            # Forward-fill only: a context bar can only inform the primary bar
            # once it has actually occurred, never ahead of it.
            aligned_close = context_close.reindex(df.index, method='ffill')
            context_returns = aligned_close.pct_change()

            corr_col = f"xasset_{context_symbol}_corr{self.corr_window}"
            df[corr_col] = primary_returns.rolling(self.corr_window).corr(context_returns)

            spread = primary_returns - context_returns
            spread_mean = spread.rolling(self.corr_window).mean()
            spread_std = spread.rolling(self.corr_window).std()
            df[f"xasset_{context_symbol}_rel_strength"] = (spread - spread_mean) / (spread_std + 1e-9)

            added += 2
            print(f"    [+] Cross-asset context added for {context_symbol} (2 columns)")

        if added == 0:
            print(f"    [!] No usable context symbols found -- cross-asset block added no features.")

        return df
