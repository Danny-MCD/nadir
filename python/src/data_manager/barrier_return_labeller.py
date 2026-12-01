import numpy as np
import pandas as pd
from pathlib import Path


class BarrierReturnLabeller:
    """
    Regression counterpart to UltimateLabeller's discrete triple-barrier classes.

    Instead of six independent win/neutral/loss columns at fixed strictness
    thresholds, this produces ONE continuous target: the realized, ATR-normalized
    return at the moment price first touches a dynamic barrier (in either
    direction) within the forward window, or the ATR-normalized return at window
    expiry if neither barrier is touched.

    Path-aware: walks the actual bar-by-bar high/low sequence inside the forward
    window rather than the aggregate max/min UltimateLabeller uses, so it knows
    which barrier was touched first rather than assuming whichever is larger.

    ATR-normalized rather than raw price/pips, consistent with the rest of this
    pipeline's stationarity design (data_cleaner.py drops raw OHLC for the same
    reason) -- a value of +1.5 means "touched the upper barrier at 1.5x the
    volatility scale used to size it," directly comparable across symbols and
    price levels, and any classification threshold can be re-derived from it
    later without re-running this labeller.
    """

    def __init__(self, target_symbol, broker_spread=0.8, timeframe_min="3m",
                 look_ahead=5, barrier_multiplier=1.5, s_start=None, s_end=None):
        self.symbol = target_symbol.upper()
        self.broker_spread = float(broker_spread)
        self.timeframe_min = f"{str(timeframe_min).replace('m', '')}m"
        self.look_ahead = look_ahead
        self.barrier_multiplier = barrier_multiplier
        self.s_start = s_start
        self.s_end = s_end

        self.root = Path(__file__).resolve().parents[3]
        self.interim_dir = self.root / "data" / "interim"

    def _auto_scale_spread(self, price):
        return self.broker_spread * (0.01 if price > 50 else 0.0001)

    def label_realized_return(self, df, col_name='target_return'):
        vol_scale = df['atr'].rolling(14).mean() if 'atr' in df.columns else (df['high'] - df['low']).rolling(14).mean()
        avg_price = df['close'].iloc[0]
        actual_spread = self._auto_scale_spread(avg_price)
        barrier_dist = np.maximum(vol_scale * self.barrier_multiplier, actual_spread * 2.0).to_numpy()

        close = df['close'].to_numpy()
        high = df['high'].to_numpy()
        low = df['low'].to_numpy()
        vol_scale_arr = vol_scale.to_numpy()
        n = len(df)
        look_ahead = self.look_ahead

        entry = close
        upper, lower = entry + barrier_dist, entry - barrier_dist

        # Vectorized first-touch search. look_ahead is small and fixed, so
        # instead of a per-row Python loop that re-walks the forward window
        # from scratch for every single bar, unroll the window offsets
        # 1..look_ahead into stacked shifted arrays and scan every row at
        # once per offset. np.argmax on the resulting boolean stack returns
        # the first True along the offset axis -- same "break on first
        # touch" semantics as the old loop, including its same-bar
        # tie-break-by-closeness rule when both barriers are crossed on the
        # same forward bar. Verified bit-identical against the old loop.
        idx = np.arange(n)
        hit_up = np.zeros((look_ahead, n), dtype=bool)
        hit_down = np.zeros((look_ahead, n), dtype=bool)
        close_at_j = np.zeros((look_ahead, n))

        for j in range(1, look_ahead + 1):
            valid = idx < (n - j)
            h_shift = np.where(valid, np.roll(high, -j), np.nan)
            l_shift = np.where(valid, np.roll(low, -j), np.nan)
            c_shift = np.where(valid, np.roll(close, -j), np.nan)
            hit_up[j - 1] = valid & (h_shift >= upper)
            hit_down[j - 1] = valid & (l_shift <= lower)
            close_at_j[j - 1] = c_shift

        hit_either = hit_up | hit_down
        found = hit_either.any(axis=0)
        first_j = np.argmax(hit_either, axis=0)

        both = hit_up[first_j, idx] & hit_down[first_j, idx]
        c_at_first = close_at_j[first_j, idx]
        # Same bar crossed both barriers -- intra-bar order is unknowable
        # from OHLC alone. Least-arbitrary call: whichever this bar's close
        # ended up nearer to.
        tie_break = np.where(
            np.abs(c_at_first - upper) < np.abs(c_at_first - lower), barrier_dist, -barrier_dist
        )
        touched = np.where(both, tie_break, np.where(hit_up[first_j, idx], barrier_dist, -barrier_dist))

        within_range = idx < (n - look_ahead)
        expiry_close = np.where(within_range, np.roll(close, -look_ahead), np.nan)
        expiry_return = expiry_close - entry

        valid_row = within_range & ~np.isnan(barrier_dist) & ~np.isnan(vol_scale_arr) & (vol_scale_arr > 0)
        safe_scale = np.where(valid_row, vol_scale_arr, 1.0)

        realized = np.where(found, touched, expiry_return) / safe_scale
        realized = np.where(valid_row, realized, np.nan)

        df[col_name] = realized
        return df

    def process_all(self):
        """Scans data/interim/ for the matching staging file (same discovery
        pattern as UltimateLabeller) and adds target_return in place."""
        if not self.interim_dir.exists():
            print(f"    [!] Discovery Failure: Staging directory data/interim does not exist.")
            return

        search_pattern = f"{self.symbol}_{self.timeframe_min}_*.parquet"
        matched_files = list(self.interim_dir.glob(search_pattern))

        if not matched_files:
            print(f"    [!] Discovery Failure: No evolving staging file found matching {search_pattern} in data/interim.")
            return

        staging_file = matched_files[0]
        print(f" [🚀] Staging File Discovered: Opening {staging_file.name} for realized-return labelling...")

        df = pd.read_parquet(staging_file)
        df = self.label_realized_return(df)

        coverage = df['target_return'].notna().mean()
        print(f"    [+] Created target_return | Coverage: {coverage:.2%} | "
              f"mean={df['target_return'].mean():.3f}  std={df['target_return'].std():.3f}")

        if self.s_start is not None and self.s_end is not None:
            print(f"    [🕒] Session Lock Tracking Context: [{self.s_start:02d}:00 to {self.s_end:02d}:00] (Deferred to Cleaner Track)")

        df.to_parquet(staging_file)
        print(f" [✔] target_return Stamped Successfully ➔ data/interim/{staging_file.name}")


if __name__ == "__main__":
    pass
