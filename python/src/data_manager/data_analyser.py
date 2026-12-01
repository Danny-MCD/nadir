import pandas as pd
import os
import glob
import re

RAW_COLUMN_MAP = {
    'OPEN': 'open', 'HIGH': 'high', 'LOW': 'low', 'CLOSE': 'close',
    'TICKVOL': 'tick_volume', 'TICK_VOLUME': 'tick_volume',
    'VOL': 'tick_volume', 'SPREAD': 'spread',
    'SWAP': 'swap',
}


def _sniff_raw_file(file_path):
    """Robust encoding & separator detection -- returns (encoding, sep,
    normalized upper-case header column names)."""
    try:
        with open(file_path, 'r', encoding='utf-16') as f:
            first_line = f.readline()
            encoding = 'utf-16'
    except UnicodeError:
        with open(file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline()
            encoding = 'utf-8'
    sep = '\t' if '\t' in first_line else ','
    columns = [re.sub(r'[<>\s\t\n]', '', c).upper() for c in first_line.split(sep)]
    return encoding, sep, columns


def is_intraday_mt5_export(file_path):
    """True only for an MT5 bar export (has TIME and CLOSE columns). The
    library's raw/{category}/{SYMBOL}/ folders also hold small daily caches
    written by alt_data/commodity_prices.py (CRUDEOIL_FRED_daily.csv,
    GOLD_daily_cache.csv, *_MT5_daily.csv) -- those have a single `date`
    column and must never be fed into the M1 pipeline."""
    try:
        _, _, columns = _sniff_raw_file(file_path)
    except (OSError, UnicodeError):
        return False
    return 'TIME' in columns and 'CLOSE' in columns


def clean_raw_mt5_export(file_path):
    """Reads one raw MT5 export (handling the encoding/separator variance
    MT5 exports are prone to) and returns a clean, time-indexed OHLCV
    dataframe. Factored out of DataAnalyser.process_raw_to_interim() so
    CrossAssetContext can reuse the exact same cleaning for a comparison
    symbol's raw export, independent of whatever symbol this run's own
    pipeline is processing."""
    encoding, sep, _ = _sniff_raw_file(file_path)

    df = pd.read_csv(file_path, sep=sep, encoding=encoding, low_memory=False)
    df.columns = [re.sub(r'[<>\s\t\n]', '', str(c)).upper() for c in df.columns]

    # Standardized Date/Time Reconstruction
    if 'DATE' in df.columns and 'TIME' in df.columns:
        date_str = df['DATE'].astype(str).str.replace('.', '-', regex=False)
        df['time_idx'] = pd.to_datetime(date_str + ' ' + df['TIME'].astype(str))
    else:
        df['time_idx'] = pd.to_datetime(df['TIME'])

    final_df = pd.DataFrame(index=df['time_idx'])
    for raw_name, target_name in RAW_COLUMN_MAP.items():
        if raw_name in df.columns:
            if target_name == 'tick_volume' and 'tick_volume' in final_df.columns: continue
            final_df[target_name] = df[raw_name].values

    final_df.index.name = 'time'
    final_df.sort_index(inplace=True)
    final_df = final_df[~final_df.index.duplicated(keep='first')]  # Remove overlaps
    return final_df


class DataAnalyser:
    def __init__(self, target_symbol):
        self.symbol = target_symbol.upper()
        self.raw_dir = f"data/raw/{self.symbol}"
        self.interim_dir = "data/interim"
        os.makedirs(self.interim_dir, exist_ok=True)

    def process_raw_to_interim(self):
        all_files = glob.glob(os.path.join(self.raw_dir, "*.csv"))
        if not all_files:
            raise FileNotFoundError(f"[!] Critical Error: No CSV files found in {self.raw_dir}")

        export_files = sorted(f for f in all_files if is_intraday_mt5_export(f))
        for skipped in sorted(set(all_files) - set(export_files)):
            print(f"    [i] Skipping {os.path.basename(skipped)} (not an MT5 bar export -- no TIME column)")
        if not export_files:
            raise FileNotFoundError(f"[!] Critical Error: No MT5 bar exports found in {self.raw_dir}")

        # Several exports (e.g. history pulled in chunks) are merged rather
        # than each overwriting the same interim file; overlaps keep the
        # first occurrence, same as within a single export.
        final_df = pd.concat([clean_raw_mt5_export(f) for f in export_files]).sort_index()
        final_df = final_df[~final_df.index.duplicated(keep='first')]

        # Parquet, not CSV: this file gets read back and rewritten at
        # near-full width multiple times downstream (resample, feature
        # engineering, labelling, regime tagging), all purely internal
        # to NADIR -- text ser/deserialization on a ~1.3M-row frame was
        # a measurable chunk of a 159-minute full run.
        output_path = os.path.join(self.interim_dir, f"cleaned_{self.symbol}_M1.parquet")
        final_df.to_parquet(output_path)
        print(f"    [✔] Success: {os.path.basename(output_path)} ({len(final_df)} rows)")