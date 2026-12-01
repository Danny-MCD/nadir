import MetaTrader5 as mt5
import pandas as pd
import sys

def get_live_sample(symbol="EURUSD", timeframe=mt5.TIMEFRAME_M1, count=100):
    # 1. Initialize connection to MT5
    if not mt5.initialize():
        print("MT5 Initialize failed. Ensure the MT5 Terminal is open.")
        mt5.shutdown()
        return

    print(f"Connected to: {mt5.account_info().company}")

    # 2. Request live bars
    # 'copy_rates_from_pos' gets bars starting from the current moment (0)
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    
    if rates is None or len(rates) == 0:
        print(f"No data found for {symbol}. Check if it's in your Market Watch.")
        mt5.shutdown()
        return

    # 3. Transform to DataFrame
    df = pd.DataFrame(rates)
    
    # Convert Unix timestamp to readable time
    df['time'] = pd.to_datetime(df['time'], unit='s')

    # 4. Data Integrity Report
    print("\n" + "="*30)
    print(f"LIVE DATA SAMPLE: {symbol}")
    print("="*30)
    print(df.head(10))

    print("\n" + "="*30)
    print("AVAILABILITY ANALYSIS (Zero Counts)")
    print("="*30)
    # Count how many zeros are in each column to spot "dead" features
    zero_report = (df == 0).sum()
    print(zero_report)
    
    # 5. Column Logic Check
    print("\n" + "="*30)
    print("FEATURE CONSISTENCY CHECK")
    print("="*30)
    if zero_report['real_volume'] == count:
        print("[!] WARNING: 'real_volume' is 100% zeros. Use 'tick_volume' for training.")
    else:
        print("[OK] 'real_volume' contains data.")
        
    if zero_report['spread'] == count:
        print("[!] WARNING: No live spread detected. Model must use a manual fixed spread.")
    else:
        print(f"[OK] Live spread detected (Avg: {df['spread'].mean():.1f} points).")

    mt5.shutdown()

if __name__ == "__main__":
    # You can change the symbol here to match your current chart
    get_live_sample("EURUSD")