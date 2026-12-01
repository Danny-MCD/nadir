import pandas as pd
import os
import re

class BaseResampler:
    def __init__(self, target_symbol, timeframes, start_year=None, active_hours=None, 
                 input_dir="data/interim", output_dir="data/resampled"):
        self.symbol = target_symbol.upper()
        self.tfs = [int(re.search(r'\d+', str(tf)).group()) for tf in timeframes if tf]
        self.start_year = start_year
        self.active_hours = active_hours
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def get_session(self, hour):
        if 0 <= hour < 8: return 1   # Asia
        elif 8 <= hour < 13: return 2  # London
        elif 13 <= hour < 21: return 3 # New York
        else: return 4                 # Close

    def resample_data(self, df, timeframe_mins):
        rule = f"{timeframe_mins}min"
        agg_map = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'tick_volume': 'sum'}
        if 'spread' in df.columns: agg_map['spread'] = 'mean'
        return df.resample(rule, origin='start_day', label='right', closed='right').agg(agg_map).dropna()

    def process(self):
        file_path = os.path.join(self.input_dir, f"cleaned_{self.symbol}_M1.parquet")
        full_df = pd.read_parquet(file_path)

        # 1. Regime Filter
        if self.start_year:
            print(f"      [>] Filtering Year >= {self.start_year}")
            full_df = full_df[full_df.index.year >= self.start_year]

        # 2. Session Filter
        if self.active_hours:
            print(f"      [>] Isolating Hours: {self.active_hours}")
            mask = pd.Series(False, index=full_df.index)
            for window in self.active_hours.split(','):
                start, end = map(int, window.split('-'))
                mask |= (full_df.index.hour >= start) & (full_df.index.hour < end)
            full_df = full_df[mask]

        processed_dfs = {tf: self.resample_data(full_df, tf) for tf in self.tfs}
        
        # Temporal Alignment
        common_start = max(df.index.min() for df in processed_dfs.values())
        common_end = min(df.index.max() for df in processed_dfs.values())
        master_clock_tf = min(self.tfs)
        master_index = processed_dfs[master_clock_tf].loc[common_start:common_end].index

        for tf in self.tfs:
            aligned_df = processed_dfs[tf].reindex(master_index, method='ffill').dropna()
            aligned_df['hour'] = aligned_df.index.hour
            aligned_df['day_of_week'] = aligned_df.index.dayofweek
            aligned_df['session'] = aligned_df['hour'].apply(self.get_session)
            
            # Formatted to strip legacy names and enforce the unified token layout
            output_name = f"{self.symbol}_{tf}m.parquet"
            aligned_df.to_parquet(os.path.join(self.output_dir, output_name))
            print(f"      [+] Created: {output_name} ({len(aligned_df)} rows)")