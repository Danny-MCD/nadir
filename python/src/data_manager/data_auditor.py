import pandas as pd
import numpy as np
import os
import glob

class DataAuditor:
    def __init__(self, target_dir="data/training_ready", target_symbol=None):
        self.target_dir = target_dir
        self.target_symbol = target_symbol

    def run_audit(self):
        """
        Performs a comprehensive data integrity check.
        Matches the visual output seen in image_584e01.jpg.
        """
        # Refactored search pattern to track the clean asset framework instead of legacy prefixes
        if self.target_symbol:
            search_pattern = f"{self.target_symbol.upper()}_*.csv"
        else:
            search_pattern = "*.csv"
            
        files = glob.glob(os.path.join(self.target_dir, search_pattern))
        
        if not files:
            print(f"[!] No synchronized production files found to audit for: {self.target_symbol if self.target_symbol else 'ALL'}")
            return

        for file in files:
            # Parse dates to ensure the index is handled correctly
            df = pd.read_csv(file, index_col=0, parse_dates=True)
            filename = os.path.basename(file)
            
            print(f"\n" + "="*60)
            print(f"COMPREHENSIVE AUDIT: {filename}")
            print("="*60)
            
            # 1. Null/Infinite Check
            null_count = df.isnull().sum().sum()
            # Handle potential non-numeric columns for inf check
            numeric_df = df.select_dtypes(include=[np.number])
            inf_count = np.isinf(numeric_df.values).sum()
            print(f"[1] DATA INTEGRITY: {null_count} Nulls, {inf_count} Infs found.")

            # 2. Class Distribution (Target Health)
            target_cols = [c for c in df.columns if 'target' in c]
            print("\n[2] STRATEGY BALANCE (Target Distributions):")
            for col in target_cols:
                dist = df[col].value_counts(normalize=True).sort_index() * 100
                dist_str = " | ".join([f"{int(val)}: {perc:.1f}%" for val, perc in dist.items()])
                print(f"    - {col.ljust(25)}: {dist_str}")

            # 3. Feature Redundancy (Correlation Matrix)
            feat_cols = [c for c in df.columns if 'target' not in c]
            # Ensure we only calculate correlation for numeric columns
            numeric_feats = df[feat_cols].select_dtypes(include=[np.number])
            corr_matrix = numeric_feats.corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [column for column in upper.columns if any(upper[column] > 0.98)]
            
            print(f"\n[3] FEATURE REDUNDANCY:")
            if to_drop:
                print(f"    [!] Found {len(to_drop)} redundant features (>98% corr):")
                print(f"        {to_drop}")
            else:
                print("    [✔] No high feature redundancy detected.")

            # 4. Outlier Detection (Z-Score > 5)
            print("\n[4] OUTLIER DETECTION:")
            outlier_found = False
            for col in feat_cols:
                if df[col].dtype in [np.float64, np.int64]:
                    # Inf values (already counted separately in [1]) poison mean/std for
                    # the whole column if left in -- exclude them so one bad row doesn't
                    # silently blind outlier detection for every other value in the column.
                    finite_col = df[col].replace([np.inf, -np.inf], np.nan)
                    col_std = finite_col.std()
                    if col_std > 0:
                        z_scores = (finite_col - finite_col.mean()) / (col_std + 1e-9)
                        outliers = (np.abs(z_scores) > 5).sum()
                        if outliers > 0:
                            print(f"    - {col.ljust(25)}: {outliers} extreme outliers detected.")
                            outlier_found = True
            if not outlier_found:
                print("    [✔] No extreme outliers found.")

        print("\n" + "="*60)
        print("AUDIT COMPLETE: If distributions are balanced (e.g., 40/60), proceed.")
        print("="*60)

if __name__ == "__main__":
    # Allows for manual testing of the auditor script
    DataAuditor().run_audit()