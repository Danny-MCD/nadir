import pandas as pd
import numpy as np
import os
from pathlib import Path

class UltimateLabeller:
    def __init__(self, target_symbol, broker_spread=0.8, timeframe_min="3m", s_start=None, s_end=None):
        self.symbol = target_symbol.upper()
        self.broker_spread = float(broker_spread)
        
        # Standardize strings to guarantee trailing 'm' characters across the engine
        self.timeframe_min = f"{str(timeframe_min).replace('m', '')}m"
        self.s_start = s_start  # Saved context parameter
        self.s_end = s_end      # Saved context parameter
        
        # Absolute pathing implementation pointing straight to the interim staging lane
        self.root = Path(__file__).resolve().parents[3]
        self.interim_dir = self.root / "data" / "interim"

    def _auto_scale_spread(self, price):
        return self.broker_spread * (0.01 if price > 50 else 0.0001)

    def apply_labels(self, df, percentile_target=70, col_name='target_70'):
        """
        INSTITUTIONAL UPGRADE: 
        1. Dynamic ATR Barriers (Volatility Sync)
        2. Time-Decay (Exits trades if move doesn't happen in 5 bars)
        3. Risk/Reward (Ensures wins are larger than losses)
        """
        look_ahead = 5 
        avg_price = df['close'].iloc[0]
        actual_spread = self._auto_scale_spread(avg_price)
        
        vol_scale = df['atr'].rolling(14).mean() if 'atr' in df.columns else (df['high'] - df['low']).rolling(14).mean()
        
        dynamic_barrier = vol_scale * (percentile_target / 50.0) 
        final_barrier = np.maximum(dynamic_barrier, actual_spread * 2.0)

        # --- FORWARD WINDOW ANALYSIS (Zero Leak Slicing) ---
        fwd_high = df['high'].shift(-look_ahead).rolling(window=look_ahead, min_periods=1).max()
        fwd_low = df['low'].shift(-look_ahead).rolling(window=look_ahead, min_periods=1).min()
        
        bull_move = fwd_high - df['close']
        bear_move = df['close'] - fwd_low

        df[col_name] = 1 
        
        stop_loss = vol_scale * 1.0
        is_bull_win = (bull_move >= final_barrier) & (bear_move < stop_loss)
        is_bear_win = (bear_move >= final_barrier) & (bull_move < stop_loss)

        df.loc[is_bull_win, col_name] = 2 
        df.loc[is_bear_win, col_name] = 0 

        # --- CONFLICT RESOLUTION ---
        conflict = is_bull_win & is_bear_win
        df.loc[conflict, col_name] = 1 
        
        return df

    def process_all(self):
        """
        DYNAMIC SCANNER ENGINE:
        Scans data/interim/ for the unique evolving staging file matching our 
        underscore/hyphen token structure for the target symbol and primary timeframe.
        """
        if not self.interim_dir.exists():
            print(f"    [!] Discovery Failure: Staging directory data/interim does not exist.")
            return

        # Target file pattern matching: {SYMBOL}_{BASE_TF}_*.parquet
        search_pattern = f"{self.symbol}_{self.timeframe_min}_*.parquet"
        matched_files = list(self.interim_dir.glob(search_pattern))

        if not matched_files:
            print(f"    [!] Discovery Failure: No evolving staging file found matching {search_pattern} in data/interim.")
            return

        # Process our single matched staging file in place
        staging_file = matched_files[0]
        print(f" [🚀] Staging File Discovered: Opening {staging_file.name} for institutional labelling...")

        df = pd.read_parquet(staging_file)
        print(f"\n--- INSTITUTIONAL GRID GENERATION: {staging_file.name} ---")
        
        # Calculate dynamic target boundaries
        target_points = [70, 75, 80, 85, 90, 95]
        for p in target_points:
            target_col = f"target_{p}"
            df = self.apply_labels(df, percentile_target=p, col_name=target_col)
            activity = (df[target_col] != 1).mean()
            print(f"    [+] Created {target_col} | Activity: {activity:.2%}")

        df['target_agnostic'] = df['target_70'] 

        if self.s_start is not None and self.s_end is not None:
            print(f"    [🕒] Session Lock Tracking Context: [{self.s_start:02d}:00 to {self.s_end:02d}:00] (Deferred to Cleaner Track)")

        # Overwrite the file in place to allow the next module to pick it up smoothly
        df.to_parquet(staging_file)
        print(f" [✔] Target Grid Stamped Successfully ➔ data/interim/{staging_file.name}")

if __name__ == "__main__":
    pass