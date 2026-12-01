"""
Non-interactive equivalent of nadir_orchestrator.py's main(), scoped to a
recent slice of history (via BaseResampler's start_year) rather than the
full 10 years -- same "bounded proof-run" pattern used for the 3m EURUSD
dataset's training slice, applied here at the FEATURE-ENGINEERING stage
instead, to keep runtime sane on the weak work PC for two brand new
timeframes (1m, 5m) that have no pre-built dataset in the shared library.

Mirrors nadir_orchestrator.py's Phase 7/7B/8/9 sequence exactly (same
classes, same call order) -- this is NOT a reimplementation, it's the same
pipeline with input() prompts replaced by function arguments. See that
module for the full interactive version and its phase-by-phase comments.

Usage:
    python scripts/build_dataset_noninteractive.py --symbol EURUSD --primary-tf 1 \
        --context-tfs 3,9,27 --regime-tf 15 --start-year 2025 \
        --enrichment economic_calendar,holiday_calendar,volatility_forecast,fractional_diff,geopolitical,weather,central_bank,macro,vix,cot,eia

    geopolitical/weather/central_bank/macro/vix/cot/eia all use their real
    default CSV paths (see alt_data_features.py) with no extra flags needed
    -- same free alt-data sources already refreshed by
    alt_data/run_alt_data_refresh.py. eia needs a registered (still free)
    API key configured first -- see eia_fetcher.py -- and degrades to
    all-default columns rather than failing if it isn't.

    economic_calendar needs the full calendar, which isn't shipped with the
    code. If it's missing, that module is skipped with a message -- pass
    --build-calendar to build it first (~5-10 minutes; same as running
    scripts/rebuild_calendar.py).
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "src"))

from data_manager.data_analyser import DataAnalyser
from data_manager.base_resampler import BaseResampler
from data_manager.feature_factory import FeatureFactory
from data_manager.data_integration import DataIntegrator
from data_manager.quantum_feature_engineer import QuantumFeatureEngineer
from data_manager.barrier_return_labeller import BarrierReturnLabeller
from data_manager.economic_calendar import EconomicCalendarFeatures
from data_manager.calendar_builder import build_calendar, has_full_calendar
from data_manager.holiday_calendar import HolidayCalendar
from data_manager.cross_asset_context import CrossAssetContext
from data_manager.volatility_forecast import VolatilityForecast
from data_manager.fractional_diff import FractionalDifferentiation
from data_manager.swap_cost import SwapCostFeatures
from data_manager.alt_data_features import (
    GeopoliticalFeatures, WeatherAnomalyFeatures, CentralBankFeatures,
    MacroFeatures, VixFeatures, COTFeatures, EIAFeatures,
)
from data_manager.data_regime import DataRegimeTagger
from data_manager.data_cleaner import AdvancedAgnosticCleaner
from data_manager.library_sync import LibrarySync
from data_manager.data_auditor import DataAuditor
from utils.local_settings import find_data_library_root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", required=True)
    p.add_argument("--primary-tf", type=int, required=True)
    p.add_argument("--context-tfs", default="", help="Comma-separated minutes, e.g. '3,9,27'")
    p.add_argument("--regime-tf", type=int, default=0, help="0 = no regime layer")
    p.add_argument("--start-year", type=int, required=True, help="BaseResampler's start_year -- bounds runtime")
    p.add_argument("--broker-spread-pips", type=float, default=0.8)
    p.add_argument("--enrichment", default="economic_calendar,holiday_calendar,volatility_forecast,fractional_diff")
    p.add_argument("--calendar-csv", default=str(REPO_ROOT / "data" / "calendar" / "event_history.csv"))
    p.add_argument("--build-calendar", action="store_true",
                   help="Build the economic calendar first if it's missing (~5-10 min)")
    p.add_argument("--holiday-csv", default=str(REPO_ROOT / "data" / "calendar" / "example_holidays.csv"))
    p.add_argument("--fractional-diff-d", type=float, default=0.4)
    p.add_argument("--generate-regression-target", action="store_true", default=True)
    p.add_argument("--barrier-multiplier", type=float, default=1.5)
    p.add_argument("--archive", action="store_true", default=True, help="Archive to the shared Data Library when done")
    args = p.parse_args()

    t_pipeline = time.time()
    symbol = args.symbol.upper()
    decimal_spread = args.broker_spread_pips / 10000
    context_tfs_list = [int(x) for x in args.context_tfs.split(",") if x.strip()]
    tfs = sorted(set([args.primary_tf] + context_tfs_list + ([args.regime_tf] if args.regime_tf else [])))
    context_token = "-".join(str(x) for x in context_tfs_list) + "m" if context_tfs_list else "0"
    regime_token = f"{args.regime_tf}m" if args.regime_tf else "0"
    enrichment_modules = [m.strip() for m in args.enrichment.split(",") if m.strip()]

    if "economic_calendar" in enrichment_modules and not has_full_calendar(args.calendar_csv):
        built = False
        if args.build_calendar:
            print(f"[*] No full economic calendar at {args.calendar_csv} -- building it (~5-10 min)")
            built = build_calendar(args.calendar_csv)
        if not built:
            print("[i] economic_calendar skipped: no full calendar. Build it with "
                  "scripts/rebuild_calendar.py or pass --build-calendar.")
            enrichment_modules.remove("economic_calendar")

    print(f"[*] Building {symbol} primary={args.primary_tf}m context={context_tfs_list} "
          f"regime={args.regime_tf}m start_year={args.start_year}")

    # Stage raw M1 from the Data Library (same as nadir_orchestrator.py Phase 1)
    library_root = find_data_library_root(REPO_ROOT)
    if not library_root:
        print("[FATAL] Could not locate the Data Library.")
        sys.exit(1)
    # Category isn't assumed -- GOLD/SILVER/etc. live under raw/metals/, not
    # raw/majors/, and a hardcoded "majors" here would silently find nothing
    # for any non-FX symbol. Same search pattern cross_asset_context.py and
    # nadir_orchestrator.py's own Phase 1 already use. Restricted to the 3
    # categories NADIR's own LibrarySync actually writes real MT5 M1 exports
    # into -- raw/energy/ and raw/geopolitical/ are the alt_data module's own
    # namespace (daily economic-series proxies, different schema entirely;
    # confirmed 2026-08-18 that raw/energy/EURUSD/EURUSD_MT5_daily.csv is a
    # DXY-study daily proxy, not the real M1 export, despite the filename).
    # Filename must match the real M1 export's own naming convention
    # specifically (SYMBOL_M1_*.csv) -- some symbol folders (confirmed for
    # GOLD) also hold an alt_data-fetched derived cache (e.g.
    # GOLD_daily_cache.csv) sitting right next to the real export, with a
    # header shaped just like an OHLC file, that a bare "*.csv" glob can't
    # tell apart from the real thing.
    raw_candidates = [
        f for cat in ("majors", "metals", "crypto")
        for f in library_root.glob(f"raw/{cat}/{symbol}/{symbol}_M1_*.csv")
    ]
    if not raw_candidates:
        print(f"[FATAL] No raw {symbol} CSV found under {library_root}/raw/*/{symbol}/")
        sys.exit(1)
    local_raw_dir = REPO_ROOT / "data" / "raw" / symbol
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    for f in raw_candidates:
        shutil.copy(f, local_raw_dir / f.name)
    print(f"[✔] Staged raw {symbol} data locally ({len(raw_candidates)} file(s)).")

    # --- Phase 7: core processing ---
    t0 = time.time()
    DataAnalyser(symbol).process_raw_to_interim()
    print(f"    [1/4] DataAnalyser done ({time.time()-t0:.1f}s)")

    t0 = time.time()
    BaseResampler(symbol, timeframes=tfs, start_year=args.start_year).process()
    print(f"    [2/4] BaseResampler done ({time.time()-t0:.1f}s)")

    raw_resampled_source = REPO_ROOT / "data" / "resampled" / f"{symbol}_{args.primary_tf}m.parquet"
    standard_ref_name = f"{symbol}_{args.primary_tf}m_{context_token}_{regime_token}.csv"
    local_ref_dest = REPO_ROOT / "data" / "backtest_reference" / standard_ref_name
    local_ref_dest.parent.mkdir(parents=True, exist_ok=True)
    # backtest_reference is a final output Azimuth reads with pd.read_csv, unlike
    # the internal-only Parquet stages upstream -- convert on the way out rather
    # than a raw shutil.copy, which would silently write Parquet bytes under a
    # .csv name.
    pd.read_parquet(raw_resampled_source).to_csv(local_ref_dest)
    print(f"[✔] Reference matrix isolated: {local_ref_dest}")

    t0 = time.time()
    factory = FeatureFactory(target_symbol=symbol)
    factory.test_spread = decimal_spread
    factory.process_all()
    print(f"    [3/4] FeatureFactory done ({time.time()-t0:.1f}s)")

    t0 = time.time()
    integrator = DataIntegrator(symbol, primary_tf=f"{args.primary_tf}m",
                                 extra_tfs=[f"{x}m" for x in context_tfs_list],
                                 regime_tf=f"{args.regime_tf}m" if args.regime_tf else f"{args.primary_tf}m")
    integrator.integrate()
    print(f"    [INT] DataIntegrator done ({time.time()-t0:.1f}s)")

    t0 = time.time()
    qfe = QuantumFeatureEngineer(target_symbol=symbol, primary_tf=f"{args.primary_tf}m",
                                  context_tfs=[f"{x}m" for x in context_tfs_list],
                                  broker_spread=decimal_spread, context_token=context_token,
                                  regime_token=regime_token)
    qfe.enrich()
    print(f"    [QFE] QuantumFeatureEngineer done ({time.time()-t0:.1f}s)")

    # --- Phase 7B: enrichment + regression target ---
    staging_path = REPO_ROOT / "data" / "interim" / f"{symbol}_{args.primary_tf}m_{context_token}_{regime_token}.parquet"
    if not staging_path.exists():
        matches = list((REPO_ROOT / "data" / "interim").glob(f"{symbol}_{args.primary_tf}m_*.parquet"))
        staging_path = matches[0] if matches else None
    if not staging_path or not staging_path.exists():
        print("[FATAL] No staging file found for enrichment.")
        sys.exit(1)

    t0 = time.time()
    enrich_df = pd.read_parquet(staging_path)
    module_runners = {
        "economic_calendar": lambda: EconomicCalendarFeatures(target_symbol=symbol, calendar_csv_path=args.calendar_csv),
        "holiday_calendar": lambda: HolidayCalendar(holiday_csv_path=args.holiday_csv),
        "cross_asset": lambda: None,  # needs context_symbols -- not auto-configurable, skipped here (see live_feature_pipeline.py's same gap)
        "volatility_forecast": lambda: VolatilityForecast(),
        "fractional_diff": lambda: FractionalDifferentiation(d=args.fractional_diff_d),
        "swap_cost": lambda: None,  # needs real broker swap points -- not auto-configurable, skipped here
        "geopolitical": lambda: GeopoliticalFeatures(),
        "weather": lambda: WeatherAnomalyFeatures(),
        "central_bank": lambda: CentralBankFeatures(target_symbol=symbol),
        "macro": lambda: MacroFeatures(),
        "vix": lambda: VixFeatures(),
        "cot": lambda: COTFeatures(target_symbol=symbol),
        "eia": lambda: EIAFeatures(),
    }
    applied = []
    for key in enrichment_modules:
        builder = module_runners.get(key)
        if builder is None:
            print(f"    [!] {key}: no non-interactive config available -- skipped (see script docstring).")
            continue
        module_instance = builder()
        if module_instance is None:
            print(f"    [!] {key}: needs per-run config not available non-interactively -- skipped.")
            continue
        try:
            enrich_df = module_instance.enrich(enrich_df)
            applied.append(key)
        except Exception as e:
            print(f"    [!] {key} enrichment failed: {e}")
    enrich_df.to_parquet(staging_path)
    print(f"    [✔] Enrichment applied: {applied} ({time.time()-t0:.1f}s)")

    if args.generate_regression_target:
        t0 = time.time()
        BarrierReturnLabeller(symbol, broker_spread=args.broker_spread_pips, timeframe_min=f"{args.primary_tf}m",
                               barrier_multiplier=args.barrier_multiplier).process_all()
        print(f"    [✔] target_return generated ({time.time()-t0:.1f}s)")

    # --- Phase 8: regime tagger ---
    if args.regime_tf:
        t0 = time.time()
        tagger = DataRegimeTagger(target_symbol=symbol, primary_tf=f"{args.primary_tf}m",
                                   regime_tf=f"{args.regime_tf}m", context_token=context_token)
        tagger.apply_macro_regimes()
        print(f"    [✔] Regime tagging done ({time.time()-t0:.1f}s)")

    # --- Phase 9: clean production sync ---
    t0 = time.time()
    target_filename = f"{symbol}_{args.primary_tf}m_{context_token}_{regime_token}.csv"
    cleaner = AdvancedAgnosticCleaner(target_symbol=symbol)
    shielded_df = cleaner.sync_to_azimuth(is_integrated=True, primary_tf=f"{args.primary_tf}m",
                                           context_token=context_token, regime_token=regime_token)
    if shielded_df is None:
        print("[FATAL] Cleaner produced no output.")
        sys.exit(1)
    nadir_train_dest = REPO_ROOT / "data" / "training_ready" / target_filename
    nadir_train_dest.parent.mkdir(parents=True, exist_ok=True)
    shielded_df.to_csv(nadir_train_dest)
    print(f"    [✔] Production matrix synced: {nadir_train_dest} ({len(shielded_df):,} rows, {time.time()-t0:.1f}s)")

    try:
        DataAuditor(target_dir="data/training_ready", target_symbol=symbol).run_audit()
    except Exception as e:
        print(f"    [!] QC audit failed (non-fatal): {e}")

    if args.archive:
        t0 = time.time()
        sync = LibrarySync(library_root=library_root)
        sync.archive_run(
            dataset_name=target_filename.replace(".csv", ""),
            training_ready_path=nadir_train_dest,
            backtest_reference_path=local_ref_dest,
            run_metadata={
                "symbol": symbol, "primary_tf": f"{args.primary_tf}m",
                "context_timeframes": context_tfs_list,
                "regime_tf": args.regime_tf or None,
                "session_hours": [0, 24],
                "broker_spread_pips": args.broker_spread_pips,
                "is_integrated": True,
                "enrichment_modules": applied,
                "has_regression_target": args.generate_regression_target,
                "start_year": args.start_year,
                "note": "Built via build_dataset_noninteractive.py -- scoped to a recent year "
                        "slice (not full 10yr history) to bound runtime on the weak work PC.",
            },
        )
        print(f"    [✔] Archived to library: {target_filename.replace('.csv', '')} ({time.time()-t0:.1f}s)")

    cleanup_targets = [REPO_ROOT / "data" / "raw", REPO_ROOT / "data" / "interim",
                       REPO_ROOT / "data" / "features", REPO_ROOT / "data" / "resampled"]
    # Only wipe training_ready/backtest_reference once the run's actually archived --
    # otherwise this run's own output would vanish with nowhere else it lives.
    # Found 2026-08-10: without this, DataAuditor's run_audit() call above (which
    # globs ALL EURUSD_*.csv under training_ready/, not just this run's own file)
    # kept re-auditing every past run's leftover file too, every single build.
    if args.archive:
        cleanup_targets += [REPO_ROOT / "data" / "training_ready", REPO_ROOT / "data" / "backtest_reference"]
    for target in cleanup_targets:
        if target.exists():
            shutil.rmtree(target)

    total = time.time() - t_pipeline
    print(f"\n[✔] DONE in {total/60:.1f} min -- {target_filename}")


if __name__ == "__main__":
    main()
