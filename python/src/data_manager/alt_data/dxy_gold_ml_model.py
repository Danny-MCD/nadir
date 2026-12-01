"""
Full ML model training: is DXY (DOLLAR_INDX) predictive of GOLD's forward
price moves, beyond what GOLD's own price history already tells you?

This is the model-based follow-up to the earlier rule-based DXY/gold
breakout-pullback test (`dxy_breakdown_gold_pullback_test.py`, unprofitable
both directions) and the flagged-but-never-run "DXY-vs-GOLD lead-lag"
open item. Rather than hand-specify a breakout rule, this lets gradient-
boosted trees and a linear baseline find ANY pattern in a broad feature
set, across 3 forward horizons (1h, 4h, 24h H1 bars).

METHODOLOGY (mirrors this project's established discipline -- see
`indicator_signal_leadlag_scan.py`'s selection-effect fix and every
"same-instrument control" lesson recorded in project memory):

  1. Build backward-looking-only technical features for BOTH DXY and GOLD
     (returns, RSI, ATR, EMA slope, z-score, Donchian position, rolling
     cross-correlation of returns) -- no target leakage into any feature.
  2. Train TWO feature sets per horizon: "gold-only" (GOLD's own features,
     the control/baseline) and "full" (gold-only + DXY features). The
     entire question this script answers is whether "full" beats
     "gold-only" out-of-sample. If it doesn't, DXY adds nothing a trader
     couldn't already see on GOLD's own chart -- exactly the trap this
     project caught once already in the cross-pair indicator scan.
  3. Walk-forward validation (5 expanding-window folds, embargoed by each
     horizon's own bar-count to prevent train/test target leakage across
     the fold boundary) -- not a single train/test split, so a lucky
     split can't manufacture a result, and per-fold consistency is
     reported the same way every backtest in this project checks
     first-half-vs-second-half stability.
  4. Two model families per feature set: Ridge (linear baseline) and
     XGBoost (nonlinear, captures interactions a linear model can't).
  5. Reports R^2, RMSE, and DIRECTIONAL ACCURACY (sign of predicted vs.
     actual forward return) out-of-sample for every (horizon, feature
     set, model) combination, plus feature importances from the full
     model, plus an economic sanity check against GOLD's real measured
     spread cost.

Data: full available aligned H1 history for DOLLAR_INDX + GOLD via live
MT5 pull (no cached DOLLAR_INDX archive exists in the Data Library),
2007-02-01 onward (GOLD's earliest available bar on this broker).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta as ta
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

START_DATE = "2007-02-01"
HORIZONS = [1, 4, 24]                 # H1 bars: 1hr, 4hr, ~1 trading day
N_FOLDS = 5
CORR_WINDOW = 50
ZSCORE_WINDOW = 100
DONCHIAN_WINDOW = 50
GOLD_SPREAD_DOLLARS = 0.34            # this broker's live-measured GOLD spread


def load_full_h1(symbol):
    import MetaTrader5 as mt5
    from datetime import datetime, timezone
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    mt5.symbol_select(symbol, True)
    start = pd.Timestamp(START_DATE, tz="UTC")
    end = datetime.now(timezone.utc)
    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_H1, start, end)
    mt5.shutdown()
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No H1 data returned for {symbol}")
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time")[["open", "high", "low", "close"]]


def build_symbol_features(df, prefix):
    """All backward-looking only -- every value at row t uses data up to
    and including t, never future data. Standard for indicator libraries
    by construction (rolling/ewm windows), verified by convention, not
    re-derived here."""
    close, high, low = df["close"], df["high"], df["low"]
    feat = pd.DataFrame(index=df.index)
    feat[f"{prefix}_ret_1"] = close.pct_change(1)
    feat[f"{prefix}_ret_4"] = close.pct_change(4)
    feat[f"{prefix}_ret_24"] = close.pct_change(24)
    feat[f"{prefix}_rsi14"] = ta.rsi(close, length=14)
    atr14 = ta.atr(high, low, close, length=14)
    feat[f"{prefix}_atr_norm"] = atr14 / close
    ema12 = ta.ema(close, length=12)
    ema26 = ta.ema(close, length=26)
    feat[f"{prefix}_ema_slope"] = (ema12 - ema26) / close
    roll_mean = close.rolling(ZSCORE_WINDOW).mean()
    roll_std = close.rolling(ZSCORE_WINDOW).std()
    feat[f"{prefix}_zscore"] = (close - roll_mean) / roll_std
    roll_high = high.rolling(DONCHIAN_WINDOW).max()
    roll_low = low.rolling(DONCHIAN_WINDOW).min()
    rng = (roll_high - roll_low).replace(0, np.nan)
    feat[f"{prefix}_donchian_pos"] = (close - roll_low) / rng
    feat[f"{prefix}_new_high"] = (close >= roll_high).astype(int)
    feat[f"{prefix}_new_low"] = (close <= roll_low).astype(int)
    return feat, close


def walk_forward_folds(n, n_folds, embargo):
    """Expanding-window folds: fold k trains on everything before its test
    block (minus an embargo of `embargo` bars right before the test start,
    since those rows' forward-return targets would otherwise reach into
    the test block). First 1/(n_folds+1) of the data is reserved purely as
    initial training history with no fold of its own."""
    fold_size = n // (n_folds + 1)
    for k in range(1, n_folds + 1):
        test_start = k * fold_size
        test_end = n if k == n_folds else (k + 1) * fold_size
        train_end = max(0, test_start - embargo)
        yield np.arange(0, train_end), np.arange(test_start, test_end)


def directional_accuracy(y_true, y_pred):
    mask = y_true != 0
    return float((np.sign(y_true[mask]) == np.sign(y_pred[mask])).mean())


def run_horizon(master, horizon, gold_close, feature_cols_gold_only, feature_cols_full):
    target = gold_close.shift(-horizon) / gold_close - 1.0
    data = master.copy()
    data["target"] = target
    data = data.dropna()
    n = len(data)
    print(f"\n--- Horizon {horizon}h: {n} usable rows after dropna ---")

    results = {}
    for set_name, cols in (("gold_only", feature_cols_gold_only), ("full", feature_cols_full)):
        for model_name in ("ridge", "xgb"):
            fold_r2, fold_rmse, fold_diracc, fold_n = [], [], [], []
            for train_idx, test_idx in walk_forward_folds(n, N_FOLDS, embargo=horizon):
                if len(train_idx) < 500 or len(test_idx) < 50:
                    continue
                X_train = data.iloc[train_idx][cols].values
                y_train = data.iloc[train_idx]["target"].values
                X_test = data.iloc[test_idx][cols].values
                y_test = data.iloc[test_idx]["target"].values

                if model_name == "ridge":
                    scaler = StandardScaler().fit(X_train)
                    model = Ridge(alpha=1.0)
                    model.fit(scaler.transform(X_train), y_train)
                    pred = model.predict(scaler.transform(X_test))
                else:
                    model = xgb.XGBRegressor(
                        n_estimators=200, max_depth=4, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                        tree_method="hist", random_state=42,
                    )
                    model.fit(X_train, y_train)
                    pred = model.predict(X_test)

                fold_r2.append(r2_score(y_test, pred))
                fold_rmse.append(np.sqrt(mean_squared_error(y_test, pred)))
                fold_diracc.append(directional_accuracy(y_test, pred))
                fold_n.append(len(test_idx))

            key = (set_name, model_name)
            results[key] = dict(r2=fold_r2, rmse=fold_rmse, diracc=fold_diracc, n=fold_n)
            mean_r2 = np.mean(fold_r2)
            mean_diracc = np.mean(fold_diracc)
            print(f"  {set_name:10s} / {model_name:5s}: mean R2={mean_r2:+.5f}  "
                  f"mean dir.acc={mean_diracc:.3f}  per-fold R2={['%.5f' % v for v in fold_r2]}")

    # Ablation: does adding DXY features beat the gold-only baseline, per model?
    print("  -- Ablation (full vs gold-only, positive = DXY features helped) --")
    for model_name in ("ridge", "xgb"):
        gold_r2 = np.mean(results[("gold_only", model_name)]["r2"])
        full_r2 = np.mean(results[("full", model_name)]["r2"])
        gold_da = np.mean(results[("gold_only", model_name)]["diracc"])
        full_da = np.mean(results[("full", model_name)]["diracc"])
        print(f"    {model_name}: delta R2 = {full_r2 - gold_r2:+.5f}   "
              f"delta dir.acc = {full_da - gold_da:+.4f}")

    return results, data


def feature_importance_report(data, feature_cols_full, horizon):
    X = data[feature_cols_full].values
    y = data["target"].values
    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
        tree_method="hist", random_state=42,
    )
    model.fit(X, y)
    importances = pd.Series(model.feature_importances_, index=feature_cols_full).sort_values(ascending=False)
    print(f"\n  Top 8 feature importances (full-sample fit, horizon {horizon}h, for interpretation only -- not an OOS metric):")
    for name, val in importances.head(8).items():
        tag = "[DXY]" if name.startswith("dxy_") else "[gold]"
        print(f"    {tag:7s} {name:20s} {val:.4f}")


def main():
    t0 = time.time()
    print("=== Loading full available H1 history for DOLLAR_INDX and GOLD ===")
    dxy = load_full_h1("DOLLAR_INDX")
    gold = load_full_h1("GOLD")
    aligned_idx = dxy.index.intersection(gold.index)
    dxy, gold = dxy.loc[aligned_idx].sort_index(), gold.loc[aligned_idx].sort_index()
    print(f"Aligned H1 bars: {len(aligned_idx)}  ({aligned_idx.min()} -> {aligned_idx.max()})")

    contemp_corr = dxy["close"].pct_change().corr(gold["close"].pct_change())
    print(f"\nContemporaneous H1 return correlation (sanity check, already well known): {contemp_corr:+.4f}")

    dxy_feat, _ = build_symbol_features(dxy, "dxy")
    gold_feat, gold_close = build_symbol_features(gold, "gold")

    corr_feat = pd.DataFrame(index=aligned_idx)
    corr_feat["dxy_gold_rollcorr"] = dxy["close"].pct_change().rolling(CORR_WINDOW).corr(gold["close"].pct_change())

    master = pd.concat([gold_feat, dxy_feat, corr_feat], axis=1)
    feature_cols_gold_only = list(gold_feat.columns)
    feature_cols_full = list(gold_feat.columns) + list(dxy_feat.columns) + ["dxy_gold_rollcorr"]

    print(f"\nFeature set: gold_only={len(feature_cols_gold_only)} cols, full={len(feature_cols_full)} cols")
    print(f"Walk-forward: {N_FOLDS} expanding folds, models = Ridge (linear baseline) + XGBoost")

    all_results = {}
    for h in HORIZONS:
        results, data = run_horizon(master, h, gold_close, feature_cols_gold_only, feature_cols_full)
        all_results[h] = results
        feature_importance_report(data, feature_cols_full, h)

    print("\n=== Economic sanity check ===")
    spread_frac = GOLD_SPREAD_DOLLARS / gold["close"].iloc[-1]
    print(f"GOLD live spread as fraction of current price: {spread_frac * 100:.4f}%")
    for h in HORIZONS:
        target = (gold_close.shift(-h) / gold_close - 1.0).dropna()
        print(f"  Horizon {h}h: mean |forward return| = {target.abs().mean() * 100:.4f}%  "
              f"(spread = {spread_frac * 100:.4f}% of price, "
              f"{'spread is a MAJOR fraction of typical move' if spread_frac > target.abs().mean() * 0.5 else 'spread is a minor fraction of typical move'})")

    print("\n=== SUMMARY: did DXY features beat GOLD's own history, out-of-sample? ===")
    for h in HORIZONS:
        for model_name in ("ridge", "xgb"):
            gold_r2 = np.mean(all_results[h][("gold_only", model_name)]["r2"])
            full_r2 = np.mean(all_results[h][("full", model_name)]["r2"])
            gold_da = np.mean(all_results[h][("gold_only", model_name)]["diracc"])
            full_da = np.mean(all_results[h][("full", model_name)]["diracc"])
            verdict = "DXY HELPED" if (full_r2 > gold_r2 and full_da > gold_da) else "no real improvement"
            print(f"  h={h:>2}h  {model_name:5s}: gold_only R2={gold_r2:+.5f} da={gold_da:.3f}  |  "
                  f"full R2={full_r2:+.5f} da={full_da:.3f}   -> {verdict}")

    out_dir = Path(__file__).resolve().parents[4] / "data" / "alt_data" / "correlated"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for h in HORIZONS:
        for (set_name, model_name), res in all_results[h].items():
            rows.append(dict(horizon=h, feature_set=set_name, model=model_name,
                              mean_r2=np.mean(res["r2"]), mean_rmse=np.mean(res["rmse"]),
                              mean_diracc=np.mean(res["diracc"]), n_folds=len(res["r2"])))
    pd.DataFrame(rows).to_csv(out_dir / "dxy_gold_ml_model_results.csv", index=False)
    print(f"\n[OK] Results written to {out_dir / 'dxy_gold_ml_model_results.csv'}")
    print(f"Total runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
