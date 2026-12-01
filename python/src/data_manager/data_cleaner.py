import pandas as pd
import numpy as np
import os
import shutil
from datetime import datetime
from pathlib import Path

class AdvancedAgnosticCleaner:
    def __init__(self, target_symbol="EURUSD", s_start=None, s_end=None):
        self.symbol = target_symbol.upper()
        self.s_start = s_start # Session Lock Start Hour
        self.s_end = s_end     # Session Lock End Hour
        self.root = Path(__file__).resolve().parents[3]
        
        # SOURCE: Temp tracking lane from data/interim
        self.interim_path = self.root / "data" / "interim"
        
        # DESTINATIONS: Nadir & Azimuth
        self.az_root = self.root.parent / "The-DAI-AZIMUTH"
        
        # Streamlined production tracks (No vault directory needed since files stay whole)
        self.dirs = {
            "n_bt": self.root / "data" / "backtest_reference",
            "n_train": self.root / "data" / "training_ready",
            "az_bt": self.az_root / "data" / "backtest_reference",
            "az_train": self.az_root / "data" / "training_ready",
        }
        
        # Ensure production paths exist locally
        for d in self.dirs.values(): 
            d.mkdir(parents=True, exist_ok=True)

        # External workstation secure archive track
        self.local_user_home = Path.home()
        self.archive_base = self.local_user_home / "Downloads" / "forex" / "datasets"

    def _purge_leaking_features(self, df):
        """
        Removes base OHLC and dynamically scrubs any multi-timeframe 
        prefixed price variations to eliminate target leakages.
        """
        leaking = ['open', 'high', 'low', 'close', 'tick_volume', 'spread']
        cols_to_drop = [c for c in leaking if c in df.columns]
        
        mtf_leaks = [
            c for c in df.columns 
            if any(f"_{leak}" in c or c.endswith(leak) for leak in leaking)
        ]
        cols_to_drop.extend(mtf_leaks)
        
        return df.drop(columns=list(set(cols_to_drop)))

    def sync_to_azimuth(self, is_integrated=False, primary_tf="3m", context_token="", regime_token="60m"):
        """
        Processes interim staging files using the strict underscore/hyphen naming format,
        locks session hours, purges price leaks, and returns the complete un-split shielded 
        dataset to the orchestrator to handle file writing and replication.
        """
        # Target this exact run's 4-slot staging file first -- falling straight to
        # interim_files[0] (whichever file glob happened to return first) risked
        # silently syncing a DIFFERENT run's leftover interim file for this same
        # symbol (e.g. a stale timeframe/regime combination from an earlier test).
        exact_name = f"{self.symbol}_{primary_tf}_{context_token}_{regime_token}.parquet"
        exact_path = self.interim_path / exact_name
        interim_files = [exact_path] if exact_path.exists() else list(self.interim_path.glob(f"{self.symbol}_*.parquet"))

        if not interim_files:
            print(f" [!] Warning: No intermediate staging files found for {self.symbol} inside data/interim.")
            return None
        if interim_files[0] != exact_path:
            print(f" [!] Warning: Exact staging file {exact_name} not found -- falling back to "
                  f"{interim_files[0].name}, which may not match this run's configuration.")

        # Process the main interim dataset tracking lane
        f = interim_files[0]
        full_df = pd.read_parquet(f).sort_index()
        
        # --- [FINAL TEMPORAL LOCK] ---
        if self.s_start is not None and self.s_end is not None:
            initial_len = len(full_df)
            full_df = full_df[(full_df.index.hour >= self.s_start) & (full_df.index.hour < self.s_end)]
            print(f" [🕒] Final Session Lock: Filtered {initial_len - len(full_df)} rows out from {f.name}.")

        # PROTECT & RETURN TRAINING TRACK (Pure features safely decoupled from price structures)
        shielded_data = self._purge_leaking_features(full_df)
        return shielded_data

if __name__ == "__main__":
    pass