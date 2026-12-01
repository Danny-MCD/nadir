import pandas as pd
import numpy as np
import os
import glob

class FeatureFactory:
    def __init__(self, input_dir="data/resampled", output_dir="data/features", target_symbol=None):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.target_symbol = target_symbol
        os.makedirs(self.output_dir, exist_ok=True)
        self.test_spread = 0.00008 

    def calculate_indicators(self, df):
        # --- 1. Institutional Trend Anchors (Preserved) ---
        df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
        df['ema_100'] = df['close'].ewm(span=100, adjust=False).mean()
        df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
        
        # --- 2. Volatility Engine (ATR) ---
        tr = pd.concat([(df['high'] - df['low']), 
                        (df['high'] - df['close'].shift(1)).abs(), 
                        (df['low'] - df['close'].shift(1)).abs()], axis=1).max(axis=1)
        df['atr'] = tr.rolling(14).mean()
        safe_atr = df['atr'] + 1e-9

        # --- 3. ATR-NORMALIZED DISTANCES (Stationary Features) ---
        df['close_dist_ema200'] = (df['close'] - df['ema_200']) / safe_atr
        df['ema_ribbon_width'] = df[['ema_50', 'ema_100', 'ema_200']].std(axis=1) / safe_atr
        df['ema_stack_bullish'] = ((df['ema_50'] > df['ema_100']) & (df['ema_100'] > df['ema_200'])).astype(int)

        # --- 4. SMC & Price Action Structure (Preserved) ---
        df['fvg_bull'] = ((df['low'] > df['high'].shift(2)) & (df['close'] > df['high'].shift(2))).astype(int)
        df['fvg_bear'] = ((df['high'] < df['low'].shift(2)) & (df['close'] < df['low'].shift(2))).astype(int)
        
        body_size = (df['close'] - df['open']).abs()
        df['displacement'] = body_size / safe_atr
        
        # SMC Market Structure (BOS)
        df['h_high_tmp'] = df['high'].rolling(window=5).max()
        df['l_low_tmp'] = df['low'].rolling(window=5).min()
        df['smc_BOS_bull'] = ((df['close'] > df['h_high_tmp'].shift(1)) & (df['displacement'] > 1.2)).astype(int)
        df['smc_BOS_bear'] = ((df['close'] < df['l_low_tmp'].shift(1)) & (df['displacement'] > 1.2)).astype(int)

        # --- 5. NEW: RELATIVE INTENSITY CORE (Plateau Breaker) ---
        # Instead of simple velocity, we measure 'Pulse' relative to the 50-bar average
        df['expansion_ratio'] = (df['high'] - df['low']) / (df['high'] - df['low']).rolling(50).mean()
        df['velocity_rel'] = df['close'].diff(3) / df['close'].diff().abs().rolling(50).mean()
        
        # --- 6. Scalper Core (Preserved) ---
        df['vol_zscore'] = ((df['high'] - df['low']) - (df['high'] - df['low']).rolling(20).mean()) / ((df['high'] - df['low']).rolling(20).std() + 1e-9)
        df['total_wick_perc'] = ((df['high'] - df[['open', 'close']].max(axis=1)) + (df[['open', 'close']].min(axis=1) - df['low'])) / ((df['high'] - df['low']) + 1e-9)

        # --- 7. Cyclical Time & Cost ---
        df['cost_efficiency'] = self.test_spread / safe_atr
        df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
        
        df.drop(columns=['h_high_tmp', 'l_low_tmp'], inplace=True)
        return df

    def process_all(self):
        # Scan files using the updated structural template: {SYMBOL}_{TF}m.parquet
        search_pattern = f"{self.target_symbol}_*.parquet" if self.target_symbol else "*.parquet"
        files = glob.glob(os.path.join(self.input_dir, search_pattern))

        for f in files:
            file_name = os.path.basename(f)

            # Explicit verification pass to skip processing legacy files if they still sit in the folder
            if file_name.startswith("resampled_") or file_name.startswith("feat_"):
                continue

            df = pd.read_parquet(f)
            df = self.calculate_indicators(df).dropna()

            # Output directly to the unified framework layout without prefix adjustments
            output_name = file_name
            df.to_parquet(os.path.join(self.output_dir, output_name))
            print(f"    [✔] Success: {output_name} (Multi-Intensity Features Integrated)")

if __name__ == "__main__":
    pass