import pandas as pd
import numpy as np
import os
from pathlib import Path

class DataIntegrator:
    def __init__(self, target_symbol, primary_tf, extra_tfs, regime_tf="60m"):
        """
        AGNOSTIC MTF INTEGRATOR
        -----------------------
        target_symbol : str (e.g. 'USDJPY')
        primary_tf    : str or int (The 'Execution' timeframe, e.g. '3m')
        extra_tfs     : list (The 'Context' timeframes, e.g. ['26m', '15m'])
        regime_tf     : str or int (The Anchor Regime timeframe, e.g. '60m')
        """
        self.symbol = target_symbol.upper()
        
        # Standardize strings to guarantee trailing 'm' characters across the engine
        self.primary_tf = f"{str(primary_tf).replace('m', '')}m"
        self.extra_tfs = [f"{str(tf).replace('m', '')}m" for tf in extra_tfs if str(tf) != str(primary_tf)]
        self.regime_tf = f"{str(regime_tf).replace('m', '')}m"
        
        # Unified folder tracks using Absolute pathing
        self.root = Path(__file__).resolve().parents[3]
        self.input_dir = self.root / "data" / "features"
        self.output_dir = self.root / "data" / "interim"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _load_feat_file(self, tf_str):
        """Helper to load features following the clean base naming format."""
        # Convert incoming variables safely to string components
        clean_tf = f"{str(tf_str).replace('m', '')}m"
        path = self.input_dir / f"{self.symbol}_{clean_tf}.parquet"

        # Alternative structural check if the baseline file strips the literal 'm' character
        if not path.exists():
            fallback_tf = str(tf_str).replace('m', '')
            fallback_path = self.input_dir / f"{self.symbol}_{fallback_tf}.parquet"
            if fallback_path.exists():
                path = fallback_path

        if not path.exists():
            print(f"    [!] Warning: Base feature file not found: {self.symbol}_{clean_tf}.parquet")
            return None
        return pd.read_parquet(path)

    def integrate(self):
        print(f"\n{'-'*20} MTF INTEGRATION ENGINE {'-'*20}")
        print(f"[*] Target Symbol: {self.symbol} | Execution TF: {self.primary_tf}")
        
        # 1. ESTABLISH THE ANCHOR (Execution Timeframe)
        master_df = self._load_feat_file(self.primary_tf)
        if master_df is None:
            print("    [!] Critical: Primary feature file missing. Aborting integration.")
            return None

        # 2. VERTICAL INTEGRATION LOOP
        for tf in self.extra_tfs:
            extra_df = self._load_feat_file(tf)
            if extra_df is None: continue
            
            # Clean tf string for clear prefix headers (e.g., 'TF26_')
            clean_tf_num = tf.replace('m', '')
            prefix = f"TF{clean_tf_num}_"
            extra_df = extra_df.add_prefix(prefix)
            
            # Join and Forward-Fill (Snaps context data to primary timestamps without future leak)
            master_df = master_df.join(extra_df, how='left')
            master_df.ffill(inplace=True)
            print(f"    [+] Integrated TF {tf} context. Columns prefixed with '{prefix}'")

        # 3. TURBOCHARGED SYNTHETIC FEATURES
        print(f"[*] Synthesizing Institutional Context Features...")
        
        # Identify the highest timeframe EMA available for Macro-Delta calculation
        macro_ema_cols = sorted([c for c in master_df.columns if 'ema_200' in c and 'TF' in c], 
                                key=lambda x: int(''.join(filter(str.isdigit, x))), reverse=True)
        
        if macro_ema_cols:
            highest_tf_ema = macro_ema_cols[0]
            # TURBO FEATURE 1: Macro Delta (Distance to highest TF EMA)
            master_df['turbo_macro_delta'] = (master_df['close'] - master_df[highest_tf_ema]) / (master_df['atr'] + 1e-9)
            
            # TURBO FEATURE 2: Trend Alignment (Binary: 1 if local and macro direction agree)
            local_bull = master_df['close'] > master_df['ema_200']
            macro_bull = master_df['close'] > master_df[highest_tf_ema]
            master_df['turbo_trend_align'] = (local_bull == macro_bull).astype(int)
            
            print(f"    [✔] Turbo-Features aligned to Macro Anchor: {highest_tf_ema}")

        # TURBO FEATURE 3: Volatility Expansion Ratio (Local ATR vs highest Macro ATR)
        macro_atr_cols = sorted([c for c in master_df.columns if 'atr' in c and 'TF' in c], 
                                key=lambda x: int(''.join(filter(str.isdigit, x))), reverse=True)
        if macro_atr_cols:
            highest_tf_atr = macro_atr_cols[0]
            master_df['turbo_vol_ratio'] = master_df['atr'] / (master_df[highest_tf_atr] + 1e-9)

        # 4. FINAL PRODUCTION EXPORT (Enforce Strict Underscore/Hyphen Naming Convention)
        # Context strings are joined together via a hyphen if multiple items exist
        context_tf_nums = [tf.replace('m', '') for tf in self.extra_tfs]
        context_token = "-".join(context_tf_nums) + "m" if context_tf_nums else ""
        
        if context_token:
            output_name = f"{self.symbol}_{self.primary_tf}_{context_token}_{self.regime_tf}.parquet"
        else:
            # Fallback if no extra context scales are chosen
            output_name = f"{self.symbol}_{self.primary_tf}_{self.regime_tf}.parquet"

        master_df.to_parquet(self.output_dir / output_name)
        
        print(f"{'-'*60}")
        print(f"SUCCESS: Evolving Staging File Created ➔ data/interim/{output_name}")
        print(f"Total Columns Ingested: {len(master_df.columns)}")
        
        return output_name

if __name__ == "__main__":
    pass