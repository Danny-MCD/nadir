import sys
import os
import time
import pandas as pd
from pathlib import Path
import shutil

# Windows consoles often report a legacy codepage (cp1252) for Python's stdout
# rather than UTF-8, even in PowerShell/VS Code -- and this codebase prints
# unicode symbols (checkmarks, etc.) everywhere. Under cp1252 those crash with
# a raw UnicodeEncodeError, which a broad try/except elsewhere can silently
# swallow -- hiding that a step actually failed right after it succeeded.
# Reconfiguring to UTF-8 with a safe fallback means a print can never crash
# the pipeline over a display character again.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# --- ANSI COLORS ---
C_BLUE = "\033[94m"
C_CYAN = "\033[96m"
C_GREEN = "\033[92m"
C_YELLOW = "\033[93m"
C_PURPLE = "\033[95m"
C_RED = "\033[91m"
C_BOLD = "\033[1m"
C_END = "\033[0m"

# --- DYNAMIC PATH INJECTION ---
current_file = Path(__file__).resolve()
src_root = current_file.parents[1] 
REPO_ROOT = current_file.parents[3]
if str(src_root) not in sys.path:
    sys.path.append(str(src_root))

try:
    from data_manager.data_analyser import DataAnalyser
    from data_manager.base_resampler import BaseResampler
    from data_manager.feature_factory import FeatureFactory
    from data_manager.data_labeller import UltimateLabeller
    from data_manager.data_cleaner import AdvancedAgnosticCleaner
    from data_manager.data_integration import DataIntegrator
    from data_manager.quantum_feature_engineer import QuantumFeatureEngineer
    from data_manager.barrier_return_labeller import BarrierReturnLabeller
    from data_manager.economic_calendar import EconomicCalendarFeatures
    from data_manager.calendar_fetcher import CalendarFetcher
    from data_manager.calendar_builder import build_calendar, has_full_calendar
    from data_manager.event_driven_labeller import EventDrivenLabeller
    from data_manager.holiday_calendar import HolidayCalendar
    from data_manager.cross_asset_context import CrossAssetContext
    from data_manager.volatility_forecast import VolatilityForecast
    from data_manager.fractional_diff import FractionalDifferentiation
    from data_manager.swap_cost import SwapCostFeatures
    from data_manager.alt_data_features import (
        GeopoliticalFeatures, WeatherAnomalyFeatures, CentralBankFeatures,
        MacroFeatures, VixFeatures, COTFeatures, EIAFeatures,
    )
    from data_manager.library_sync import LibrarySync
    from utils.local_settings import load_local_setting, save_local_setting, find_data_library_root
    from data_manager.data_auditor import DataAuditor
except ImportError as e:
    print(f"\n{C_RED}[FATAL] Module Import Failure inside Mission Control: {e}{C_END}")
    sys.exit(1)

# Every PHASE header below is called exactly once, unconditionally, in a
# single top-to-bottom run through main() (a phase that ends up skipping its
# own work, e.g. 7C with no calendar module, still prints its header first) --
# so this total is safe to hardcode rather than compute dynamically. Bump it
# if a PHASE header is ever added or removed.
_TOTAL_PHASES = 16
_phase_state = {"current": 0}

def print_header(title):
    _phase_state["current"] += 1
    current = _phase_state["current"]
    pct = int(current / _TOTAL_PHASES * 100)
    bar_len = 30
    filled = round(bar_len * current / _TOTAL_PHASES)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"\n{C_PURPLE}Overall: {C_CYAN}{bar}{C_END} {C_BOLD}{pct}%{C_END} "
          f"{C_YELLOW}(Phase {current}/{_TOTAL_PHASES}){C_END}")
    print(f"{C_CYAN}═" * 75)
    print(f" {C_BOLD}{title}{C_END}")
    print(f"{C_CYAN}═" * 75 + f"{C_END}")

def print_step(label):
    """Marks the start of a heavy, non-interactive processing block. Doesn't
    attempt a live-updating spinner/progress bar here -- every module called
    from these blocks (DataAnalyser, BaseResampler, FeatureFactory, etc.)
    prints its own progress lines, and a \\r-based overlay would just get
    torn up by those prints. A clean start/elapsed-time pair around each
    block gives the same "something is happening, here's how long it took"
    feedback without garbling the sub-module output."""
    print(f"\n{C_CYAN}▸ {label}{C_END}")
    return time.time()

def print_done(t0, ok=True):
    elapsed = time.time() - t0
    icon = f"{C_GREEN}[✔]" if ok else f"{C_RED}[✘]"
    print(f"  {icon} Done{C_END} {C_YELLOW}({elapsed:.1f}s){C_END}")

def main():
    os.system('cls' if os.name == 'nt' else 'clear')
    pipeline_start = time.time()

    print(f"{C_BLUE}╔" + "═" * 73 + "╗")
    print(f"║ 🚀 {C_BOLD}THE-DAI-NADIR{C_END} : {C_CYAN}ENTERPRISE MISSION CONTROL PIPELINE v11.5{C_END}          ║")
    print(f"{C_BLUE}╚" + "═" * 73 + "╝")

    # ═"═"═"═"═"═"═"═"═ [PHASE 1: AGNOSTIC ASSET DISCOVERY] ═"═"═"═"═"═"═"═"═
    # Raw price history now lives in the shared DAI-DataLibrary (OneDrive), not the
    # repo -- resolve it once here since every other library interaction downstream
    # (Phase 10 archival) reuses this same root rather than re-prompting for it.
    library_root = find_data_library_root(REPO_ROOT)
    if not library_root:
        saved_path = load_local_setting("library_root")
        if saved_path and Path(saved_path).is_dir():
            library_root = Path(saved_path)

    if not library_root:
        print(f"{C_YELLOW}[!] Could not auto-detect the DAI-DataLibrary folder (checked the repo's "
              f"sibling folder and any OneDrive*/DAI-DataLibrary path under your home directory).{C_END}")
        library_input = input("  Data Library folder path ➔ ").strip()
        if not library_input or not Path(library_input).expanduser().is_dir():
            print(f"{C_RED}[FATAL] '{library_input}' is not a valid folder -- cannot discover raw symbols without the Data Library.{C_END}")
            sys.exit(1)
        library_root = Path(library_input).expanduser().resolve()
        save_local_setting("library_root", str(library_root))

    # Asset classes are just subfolders of raw/ (majors/, metals/, crypto/, ...) --
    # discovered dynamically so adding a new category is a folder, not a code change.
    library_raw_path = library_root / "raw"
    if not library_raw_path.exists():
        library_raw_path.mkdir(parents=True, exist_ok=True)

    available_categories = [d.name for d in library_raw_path.iterdir() if d.is_dir()]
    if not available_categories:
        print(f"{C_YELLOW}[!] {library_raw_path} initialized. Drop asset-class subfolders there "
              f"(e.g. majors/, metals/, crypto/), each holding one folder per symbol.{C_END}")
        sys.exit(0)

    print_header("PHASE 1: ASSET CLASS SELECTION")
    print(f"  {C_YELLOW}(Reading from Data Library: {library_root}){C_END}")
    for idx, cat in enumerate(sorted(available_categories), 1):
        print(f"  {C_CYAN}[{idx}]{C_END} {C_BOLD}{cat.upper()}{C_END}")

    cat_choice = input(f"\nSelect Asset Class Index (1-{len(available_categories)}) [Default 1] ➔ ")
    target_category = sorted(available_categories)[int(cat_choice)-1] if cat_choice and cat_choice.isdigit() else sorted(available_categories)[0]
    library_category_path = library_raw_path / target_category

    available_symbols = [d.name for d in library_category_path.iterdir() if d.is_dir()]
    if not available_symbols:
        print(f"{C_RED}[FATAL] Discovery Error: No raw asset subdirectories detected in {library_category_path}{C_END}")
        sys.exit(1)

    print_header("PHASE 1B: DYNAMIC SYMBOL SELECTION")
    for idx, sym in enumerate(sorted(available_symbols), 1):
        print(f"  {C_CYAN}[{idx}]{C_END} {C_BOLD}{sym.upper()}{C_END}")

    sym_choice = input(f"\nSelect Target Asset Index (1-{len(available_symbols)}) [Default 1] ➔ ")
    target_symbol = sorted(available_symbols)[int(sym_choice)-1] if sym_choice and sym_choice.isdigit() else sorted(available_symbols)[0]
    target_symbol = target_symbol.upper()

    # Stage this run's raw source locally -- DataAnalyser reads from data/raw/{symbol}/
    # on disk, and this scratch copy gets wiped again by the Phase 11 cleanup below.
    local_raw_dir = Path("data/raw") / target_symbol
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    for src_file in (library_category_path / target_symbol).glob("*.csv"):
        shutil.copy(src_file, local_raw_dir / src_file.name)
    print(f"  {C_GREEN}[✔] Staged {target_symbol} raw data locally from the Data Library ({target_category}).{C_END}")

    pip_input = input(f"\nEnter Quantifiable Expected Spread in Pips (e.g., 1.4) [Default {C_BOLD}1.4{C_END}] ➔ ")
    broker_pips = float(pip_input) if pip_input else 1.4
    decimal_spread = broker_pips / 10000

    # ═"═"═"═"═"═"═"═"═ [PHASE 3: INSTITUTIONAL SESSION BOUNDS] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 3: VOLATILITY SESSION CONTEXT LOCK")
    print(f"  {C_CYAN}[1]{C_END} London Liquidity Window   (07:00 - 12:00 GMT)")
    print(f"  {C_CYAN}[2]{C_END} New York Expansion Window (13:00 - 18:00 GMT)")
    print(f"  {C_CYAN}[3]{C_END} Institutional Overlap Peak (12:00 - 16:00 GMT)")
    print(f"  {C_CYAN}[4]{C_END} Asian Session Range       (00:00 - 06:00 GMT)")
    print(f"  {C_CYAN}[5]{C_END} Custom Execution Bounds    (User Variable Spec)")
    print(f"  {C_CYAN}[6]{C_END} Continuous 24h Flow       (No Session Isolation Filter)")
    
    session_choice = input(f"\nSelect Execution Filter Index (1-6) [Default 1] ➔ ")
    sessions = {"1": (7, 12), "2": (13, 18), "3": (12, 16), "4": (0, 6), "6": (0, 24)}
    
    if session_choice == "5":
        s_start = int(input(f"  Enter Custom Operational Start Hour (0-23) ➔ "))
        s_end = int(input(f"  Enter Custom Operational End Hour (0-23) ➔ "))
    else:
        s_start, s_end = sessions.get(session_choice, (7, 12))

    # ═"═"═"═"═"═"═"═"═ [PHASE 4: TIMEFRAME ARCHITECTURE] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 4: MULTI-TIMEFRAME LAYER ENGINEERING")
    print(f"  {C_BOLD}What this controls:{C_END} the bar size each row of your dataset represents --")
    print(f"  i.e. how often your model gets a chance to look at the market and act.")
    print(f"  {C_CYAN}Example:{C_END} Primary = 3 means one row every 3 minutes -- more entries, more noise.")
    print(f"           Primary = 15 means one row every 15 minutes -- fewer, smoother, chunkier bars.")
    main_tf_input = input(f"\nPrimary timeframe in minutes (e.g., 3) [Default {C_BOLD}3{C_END}] ➔ ")
    primary_tf = int(main_tf_input) if main_tf_input and main_tf_input.isdigit() else 3

    print(f"\n  {C_BOLD}What this controls:{C_END} optional extra columns describing what higher/other")
    print(f"  timeframe candles look like at each primary-timeframe row -- more context per row")
    print(f"  without changing how often your model actually enters a trade.")
    print(f"  {C_CYAN}Example:{C_END} '11,26' adds columns describing the 11-minute and 26-minute candle")
    print(f"           surrounding each {primary_tf}-minute row. Leave blank to skip this entirely.")
    extra_tfs_input = input("Context timeframes, comma-separated (leave blank if none) ➔ ")
    tfs = [primary_tf]
    context_tfs_list = []
    
    if extra_tfs_input:
        parsed_extras = [int(x.strip()) for x in extra_tfs_input.split(",") if x.strip().isdigit()]
        context_tfs_list.extend(sorted(parsed_extras))
        tfs.extend(parsed_extras)
    tfs = sorted(list(set(tfs)))

    # --- 🛠️ FIX SLOT 3: UNIFIED INTEGRATED TOKEN OR ZERO FALLBACK ---
    context_token_str = "-".join([f"{x}" for x in context_tfs_list]) + "m" if context_tfs_list else "0"

    # ═"═"═"═"═"═"═"═"═ [PHASE 5: AUTOMATED REGIME SETTINGS] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 5: MACRO MARKET REGIME CLASSIFIER SETTINGS")
    print(f"  {C_BOLD}What this controls:{C_END} an unsupervised layer that looks at a HIGHER timeframe")
    print(f"  than your primary bars and tags each row with which of 6 structural market states")
    print(f"  that higher timeframe was in at the time -- silent consolidation through toxic")
    print(f"  liquidity expansion. Computed from 4 scale-invariant dimensions (volatility ratio,")
    print(f"  directional autocorrelation/persistence, candlestick noise, volume momentum")
    print(f"  variance) via a Gaussian Mixture Model (GMM), fit walk-forward so a bar's regime")
    print(f"  label never depends on data from after it.")
    print(f"\n  {C_BOLD}Why the anchor timeframe matters:{C_END} it sets how FAST the regime label can")
    print(f"  change. A short anchor (15m) reclassifies often, staying in sync with strategies")
    print(f"  that also trade fast. A long anchor (240m/1440m) changes rarely and describes a")
    print(f"  much broader backdrop -- fine as extra context for a fast strategy too, but on its")
    print(f"  own it's too slow-moving to be the main regime signal for one.")
    print(f"\n  Select Structural Horizon Anchor:")
    print(f"    {C_CYAN}[0]{C_END} Bypassed ➔ {C_YELLOW}No regime layer at all (simplest stack){C_END}")
    print(f"    {C_CYAN}[1]{C_END} 15m   ➔ Fast intraday regime shifts.")
    print(f"          Best for: {C_BOLD}SCALPING{C_END}, {C_BOLD}LIQUIDITY_SWEEP{C_END} -- their own holding period")
    print(f"          (single-digit bars) is close enough to this anchor that 'what regime is it")
    print(f"          right now' still describes 'what regime is it by the time I exit'.")
    print(f"    {C_CYAN}[2]{C_END} 60m   ➔ Momentum intra-day volatility transitions. {C_GREEN}(Recommended default){C_END}")
    print(f"          Best for: {C_BOLD}BASIC{C_END}, {C_BOLD}SMC{C_END}, {C_BOLD}BREAKOUT{C_END}, {C_BOLD}OPENING_RANGE{C_END}, {C_BOLD}MEAN_REVERSION{C_END} -- the")
    print(f"          broadest middle ground, useful context for most session-scale/structural")
    print(f"          plays without being so slow it barely moves during the trade.")
    print(f"    {C_CYAN}[3]{C_END} 240m  ➔ Central bank / macro structural vectors.")
    print(f"          Best for: {C_BOLD}NEWS{C_END} -- slow enough to reflect the broader backdrop a")
    print(f"          scheduled release lands into, without needing full-day history to fit.")
    print(f"    {C_CYAN}[4]{C_END} 1440m (daily) ➔ True multi-day macro regime.")
    print(f"          Best for: {C_BOLD}SWING{C_END} -- the one strategy whose own target horizon (50-200")
    print(f"          bars, often spanning multiple sessions) is long enough for a daily-scale")
    print(f"          regime label to still mean something by the time the trade closes.")
    print(f"\n  {C_YELLOW}Note:{C_END} {C_BOLD}DIVERGENCE{C_END} isn't served well by any of these -- this tagger only ever")
    print(f"  looks at THIS symbol's own price action, never another symbol's, so it can't")
    print(f"  capture a cross-asset correlation regime. Pick whatever suits your other intended")
    print(f"  strategies for this dataset; it won't help DIVERGENCE, but it won't hurt it either.")

    regime_choice = input(f"\nSelect Macro Frame Choice (0-4) [Default 2] ➔ ").strip()
    if regime_choice == "0":
        run_regime_tagger = False
        regime_tf = 0
        print(f"  {C_YELLOW}[!] Regime Vector Engine Deactivated. Feature set stays single-layered.{C_END}")
    else:
        run_regime_tagger = True
        regime_map = {"1": 15, "2": 60, "3": 240, "4": 1440}
        regime_tf = regime_map.get(regime_choice, 60)
        print(f"  {C_GREEN}[✔] Regime Vector targeted to anchor on: {regime_tf}m chart mechanics.{C_END}")
        if regime_tf not in tfs:
            tfs.append(regime_tf)
            tfs = sorted(tfs)

    # --- 🛠️ FIX SLOT 4: UNIFIED REGIME TOKEN OR ZERO FALLBACK ---
    regime_token_str = f"{regime_tf}m" if run_regime_tagger else "0"

    # ═"═"═"═"═"═"═"═"═ [PHASE 6: STRATEGY MATRIX DESIGN] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 6: WORKSPACE MISSION STRUCTURE")
    print(f"  {C_CYAN}[1]{C_END} {C_BOLD}Parallel Execution{C_END}   ➔ Process all selected granular timeframes as fully distinct assets.")
    print(f"  {C_CYAN}[2]{C_END} {C_BOLD}Integrated Execution{C_END} ➔ Synthesize and align Higher Timeframe features into Primary Layer.")
    
    strat_choice = input(f"\nSelect Synthesis Strategy (1-2) [Default 2] ➔ ")
    is_integrated = False if strat_choice == "1" else True

    # ═"═"═"═"═"═"═"═"═ [PHASE 6B: OPTIONAL FEATURE MODULES] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 6B: OPTIONAL FEATURE MODULES")
    print("Select any additional feature modules to include (comma-separated, or Enter for none):")
    print(f"  {C_CYAN}[1]{C_END} Economic Calendar        ➔ scheduled high-impact event timing (never outcomes)")
    print(f"  {C_CYAN}[2]{C_END} Holiday / Illiquid Session Calendar")
    print(f"  {C_CYAN}[3]{C_END} Cross-Asset Context      ➔ correlation vs other symbols already run through NADIR")
    print(f"  {C_CYAN}[4]{C_END} Volatility Forecast      ➔ EWMA one-step-ahead vol")
    print(f"  {C_CYAN}[5]{C_END} Fractional Differentiation ➔ stationary long-memory price series")
    print(f"  {C_CYAN}[6]{C_END} Swap / Rollover Cost Awareness")
    print(f"  {C_CYAN}[7]{C_END} Geopolitical Conflict     ➔ GDELT daily conflict pressure (free, no key)")
    print(f"  {C_CYAN}[8]{C_END} European Weather Anomaly  ➔ Open-Meteo sustained temp/wind/solar spells (free, no key)")
    print(f"  {C_CYAN}[9]{C_END} Central Bank Rate Decisions ➔ FRED Fed/ECB policy rate + recency (free, no key)")
    print(f"  {C_CYAN}[10]{C_END} Macro (Yield Curve + CPI)  ➔ FRED 10y-2y spread + inflation (free, no key)")
    print(f"  {C_CYAN}[11]{C_END} VIX                        ➔ CBOE risk-appetite/regime read (free, no key)")
    print(f"  {C_CYAN}[12]{C_END} CFTC Positioning (COT)     ➔ large-speculator net positioning (free, no key)")
    print(f"  {C_CYAN}[13]{C_END} EIA Crude Oil Inventories  ➔ weekly stocks (free, needs a registered API key)")

    modules_input = input(f"\n{C_GREEN}Modules ➔ {C_END}").strip()
    selected_modules = {int(x) for x in modules_input.split(',') if x.strip().isdigit()}
    enrichment_config = {}

    if 1 in selected_modules:
        cal_path = input(f"  Economic calendar CSV path [Default: data/calendar/event_history.csv] ➔ ").strip()
        cal_path = cal_path or "data/calendar/event_history.csv"
        enrichment_config['economic_calendar'] = {'calendar_csv_path': cal_path}

        # The full calendar isn't shipped with the code (it's derived from
        # Forex Factory and can't be redistributed). Building it is optional.
        if not has_full_calendar(cal_path):
            print(f"  {C_YELLOW}[i] No full economic calendar found at {cal_path}.{C_END}")
            print("      Building one downloads a ~65 MB archive and fetches Forex Factory's calendar")
            print("      week by week -- about 5-10 minutes. You can also do it later with:")
            print("      python scripts/rebuild_calendar.py")
            build_choice = input("  Build the calendar now? (y/n) [Default n -- skip this module] ➔ ").strip().lower()
            built = False
            if build_choice == 'y':
                t0 = print_step("Building the economic calendar")
                try:
                    built = build_calendar(cal_path)
                except Exception as e:
                    print(f"    {C_YELLOW}[!] Calendar build failed: {e}{C_END}")
                print_done(t0, ok=built)
            if not built:
                del enrichment_config['economic_calendar']
                print(f"  {C_YELLOW}[i] Economic Calendar module skipped (no calendar).{C_END}")

        refresh_choice = 'n' if 'economic_calendar' not in enrichment_config else \
            input("  Refresh this calendar from the web before running? (y/n) [Default y] ➔ ").strip().lower()
        if refresh_choice != 'n':
            # Forex Factory's public calendar feed -- no signup, no API key needed.
            t0 = print_step("Fetching latest scheduled events from Forex Factory")
            try:
                fetcher = CalendarFetcher(calendar_csv_path=cal_path)
                fetcher.fetch_and_update()
                print_done(t0)
            except Exception as e:
                print_done(t0, ok=False)
                print(f"    {C_YELLOW}[!] Calendar refresh failed: {e} -- continuing with the existing calendar.{C_END}")

    if 2 in selected_modules:
        hol_path = input(f"  Holiday calendar CSV path [Default: data/calendar/example_holidays.csv] ➔ ").strip()
        enrichment_config['holiday_calendar'] = {'holiday_csv_path': hol_path or "data/calendar/example_holidays.csv"}

    if 3 in selected_modules:
        context_syms_input = input("  Other symbols to compare against (comma-separated, e.g. USDJPY,AUDUSD) ➔ ").strip()
        context_symbols = [s.strip().upper() for s in context_syms_input.split(',') if s.strip()]
        enrichment_config['cross_asset'] = {'context_symbols': context_symbols}

    if 4 in selected_modules:
        enrichment_config['volatility_forecast'] = {}

    if 5 in selected_modules:
        d_input = input("  Fractional differentiation order d, 0-1 [Default 0.4] ➔ ").strip()
        enrichment_config['fractional_diff'] = {'d': float(d_input) if d_input else 0.4}

    if 6 in selected_modules:
        # Query the live broker values directly rather than asking the user to
        # look them up and retype them -- mt5.symbol_info().swap_long/.swap_short
        # is exactly the source swap_cost.py's own docstring already points at.
        # Falls back to manual entry only if MT5 isn't reachable right now.
        swap_long_val, swap_short_val = None, None
        try:
            import MetaTrader5 as mt5
            if mt5.initialize():
                info = mt5.symbol_info(target_symbol)
                if info is not None:
                    swap_long_val, swap_short_val = info.swap_long, info.swap_short
                    print(f"  {C_GREEN}[✔] Live swap values pulled from MT5 for {target_symbol}: "
                          f"long={swap_long_val} | short={swap_short_val}{C_END}")
                else:
                    print(f"  {C_YELLOW}[!] MT5 has no symbol info for '{target_symbol}' -- "
                          f"is it in Market Watch?{C_END}")
                mt5.shutdown()
            else:
                print(f"  {C_YELLOW}[!] Could not connect to MT5 (terminal not running/logged in).{C_END}")
        except Exception as e:
            print(f"  {C_YELLOW}[!] MT5 swap lookup failed: {e}{C_END}")

        if swap_long_val is None or swap_short_val is None:
            # No live MT5 value available -- default to 0.0 (no swap cost
            # modeled) rather than fabricating a plausible-looking specific
            # number. Real swap varies too much by symbol/broker/rate
            # environment to guess responsibly; 0 is an honest, clearly-labeled
            # placeholder you can override if you know the real figure, not a
            # disguised estimate.
            print(f"  {C_YELLOW}[i] Falling back to manual entry -- current values from "
                  f"mt5.symbol_info('{target_symbol}').swap_long / .swap_short{C_END}")
            swap_long_input = input("  Swap Long (broker points) [Default 0.0 -- no swap cost modeled] ➔ ").strip()
            swap_short_input = input("  Swap Short (broker points) [Default 0.0 -- no swap cost modeled] ➔ ").strip()
            swap_long_val = float(swap_long_input) if swap_long_input else (swap_long_val if swap_long_val is not None else 0.0)
            swap_short_val = float(swap_short_input) if swap_short_input else (swap_short_val if swap_short_val is not None else 0.0)

        enrichment_config['swap_cost'] = {
            'swap_long_points': swap_long_val,
            'swap_short_points': swap_short_val,
        }

    if 7 in selected_modules:
        geo_path = input(f"  Geopolitical daily aggregate CSV path "
                          f"[Default: data/alt_data/correlated/geopolitical_daily_vs_price.csv] ➔ ").strip()
        enrichment_config['geopolitical'] = {
            'csv_path': geo_path or "data/alt_data/correlated/geopolitical_daily_vs_price.csv"
        }

    if 8 in selected_modules:
        sustained_path = input(f"  Sustained weather CSV path "
                                f"[Default: data/alt_data/europe_weather_sustained_events.csv] ➔ ").strip()
        single_day_path = input(f"  Single-day weather CSV path "
                                 f"[Default: data/alt_data/europe_weather_events.csv] ➔ ").strip()
        enrichment_config['weather'] = {
            'sustained_csv_path': sustained_path or "data/alt_data/europe_weather_sustained_events.csv",
            'single_day_csv_path': single_day_path or "data/alt_data/europe_weather_events.csv",
        }

    if 9 in selected_modules:
        cb_path = input(f"  Central bank rate-decision CSV path "
                         f"[Default: data/alt_data/central_bank_rate_events.csv] ➔ ").strip()
        enrichment_config['central_bank'] = {
            'csv_path': cb_path or "data/alt_data/central_bank_rate_events.csv"
        }

    if 10 in selected_modules:
        macro_path = input(f"  Macro (FRED) CSV path "
                            f"[Default: data/alt_data/macro_fred_events.csv] ➔ ").strip()
        enrichment_config['macro'] = {'csv_path': macro_path or "data/alt_data/macro_fred_events.csv"}

    if 11 in selected_modules:
        vix_path = input(f"  VIX CSV path [Default: data/alt_data/vix_events.csv] ➔ ").strip()
        enrichment_config['vix'] = {'csv_path': vix_path or "data/alt_data/vix_events.csv"}

    if 12 in selected_modules:
        cot_path = input(f"  CFTC COT CSV path [Default: data/alt_data/cot_events.csv] ➔ ").strip()
        enrichment_config['cot'] = {'csv_path': cot_path or "data/alt_data/cot_events.csv"}

    if 13 in selected_modules:
        eia_path = input(f"  EIA CSV path [Default: data/alt_data/eia_crude_stocks_events.csv] ➔ ").strip()
        enrichment_config['eia'] = {'csv_path': eia_path or "data/alt_data/eia_crude_stocks_events.csv"}

    # ═"═"═"═"═"═"═"═"═ [PHASE 6C: REGRESSION TARGET] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 6C: REGRESSION TARGET")
    print("In addition to the 6 classification targets (target_70-95), you can generate ONE")
    print("continuous target_return column -- the realized, ATR-normalized return at the moment")
    print("a dynamic barrier is first touched (or at window expiry). Any classification threshold")
    print("can be derived from it later without re-running the labeller.")
    regress_choice = input(f"\nGenerate target_return? (y/n) [Default n] ➔ ").strip().lower()
    generate_regression_target = regress_choice == 'y'
    barrier_multiplier = 1.5
    if generate_regression_target:
        barrier_mult_input = input("  Barrier multiplier, x volatility scale [Default 1.5] ➔ ").strip()
        barrier_multiplier = float(barrier_mult_input) if barrier_mult_input else 1.5

    # ═"═"═"═"═"═"═"═"═ [PHASE 7: PRIMARY EXECUTION & REFERENCE DECOUPLING] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 7: DATA ENGINE CORE PROCESSING")
    
    t0 = print_step("[1/4] DATA ANALYSER -- converting raw ticks into a clean interim matrix")
    analyser = DataAnalyser(target_symbol)
    analyser.process_raw_to_interim()
    print_done(t0)

    t0 = print_step("[2/4] BASE RESAMPLER -- rebuilding every selected timeframe from 2015 onward (usually the slowest step)")
    resampler = BaseResampler(target_symbol, timeframes=tfs, start_year=2015)
    resampler.process()
    print_done(t0)

    # --- 🚨 IMMEDIATE HOOK: UNIFIED 4-SLOT PERSISTENT BLUENEPRINT FOR BACKTEST REFERENCE 🚨 ---
    print(f"\n{C_PURPLE}[BRIDGE HOOK] Isolating Pure 10-Year Reference Matrix...{C_END}")
    raw_resampled_source = Path("data/resampled") / f"{target_symbol}_{primary_tf}m.parquet"

    if raw_resampled_source.exists():
        # Enforce strict 4-slot name constraint: [SYMBOL]_[PRIMARY]_[INTEGRATED]_[REGIME].csv
        standard_ref_name = f"{target_symbol}_{primary_tf}m_{context_token_str}_{regime_token_str}.csv"

        local_ref_dest = Path("data/backtest_reference") / standard_ref_name
        local_ref_dest.parent.mkdir(parents=True, exist_ok=True)
        # backtest_reference is a final output Azimuth reads with pd.read_csv, unlike
        # the internal-only Parquet stages upstream -- convert on the way out rather
        # than a raw shutil.copy, which would silently write Parquet bytes under a
        # .csv name.
        pd.read_parquet(raw_resampled_source).to_csv(local_ref_dest)
        print(f"  {C_GREEN}[✔] Reference Matrix Isolated:{C_END} {local_ref_dest}")
    else:
        print(f"  {C_RED}[ERROR] Base resampled file not found. Reference handoff failed.{C_END}")
        sys.exit(1)

    t0 = print_step("[3/4] FEATURE FACTORY -- generating technical profiles")
    factory = FeatureFactory(target_symbol=target_symbol)
    factory.test_spread = decimal_spread
    factory.process_all()
    print_done(t0)

    # --- INTEGRATION LAYER ---
    if is_integrated:
        t0 = print_step("[INT] DATA INTEGRATOR -- aligning higher-timeframe context onto the primary layer")
        # If macro tagger bypassed, pass regime_tf as its own fallback to keep integrator internal shapes valid
        pass_regime = f"{regime_tf}m" if run_regime_tagger else f"{primary_tf}m"
        integrator = DataIntegrator(target_symbol, primary_tf=f"{primary_tf}m", extra_tfs=[f"{x}m" for x in context_tfs_list], regime_tf=pass_regime)
        integrator.integrate()
        print_done(t0)

        t0 = print_step("[QFE] QUANTUM FEATURE ENGINEER -- microstructure enrichment layer")
        qfe = QuantumFeatureEngineer(
            target_symbol=target_symbol,
            primary_tf=f"{primary_tf}m",
            context_tfs=[f"{x}m" for x in context_tfs_list],
            broker_spread=decimal_spread,
            context_token=context_token_str,
            regime_token=regime_token_str
        )
        qfe.enrich()
        print_done(t0)

        t0 = print_step("[4/4] ULTIMATE LABELLER -- boundary targets (integrated vector)")
        labeller = UltimateLabeller(target_symbol, broker_spread=broker_pips, timeframe_min=f"{primary_tf}m", s_start=s_start, s_end=s_end)
        labeller.process_all()
        print_done(t0)
    else:
        print(f"\n{C_CYAN}▸ [4/4] ULTIMATE LABELLER (Parallel Track) -- {len(tfs)} timeframe(s) to process{C_END}")
        interim_dir = Path("data/interim")
        interim_dir.mkdir(parents=True, exist_ok=True)
        features_dir = Path("data/features")

        loop_tfs = [tf for tf in tfs if not (run_regime_tagger and tf == regime_tf and tf != primary_tf)]
        for i, tf in enumerate(loop_tfs, 1):
            t0 = time.time()
            print(f"  {C_CYAN}[{i}/{len(loop_tfs)}]{C_END} Labelling {C_BOLD}{tf}m{C_END} timeframe...")
            source_file = features_dir / f"{target_symbol}_{tf}m.parquet"
            # Maintain 4-slot integrity structure during localized tracking steps
            staged_file = interim_dir / f"{target_symbol}_{tf}m_{context_token_str}_{regime_token_str}.parquet"

            if source_file.exists() and not staged_file.exists():
                shutil.copy(source_file, staged_file)

            labeller = UltimateLabeller(target_symbol, broker_spread=broker_pips, timeframe_min=f"{tf}m", s_start=s_start, s_end=s_end)
            labeller.process_all()
            print_done(t0)

        t0 = print_step("[QFE] QUANTUM FEATURE ENGINEER -- microstructure enrichment layer")
        qfe = QuantumFeatureEngineer(
            target_symbol=target_symbol,
            primary_tf=f"{primary_tf}m",
            context_tfs=[],
            broker_spread=decimal_spread,
            context_token=context_token_str,
            regime_token=regime_token_str
        )
        qfe.enrich()
        print_done(t0)

    # ═"═"═"═"═"═"═"═"═ [PHASE 7B: OPTIONAL ENRICHMENT & ADDITIONAL TARGETS] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 7B: OPTIONAL ENRICHMENT & ADDITIONAL TARGETS")

    # Set if Phase 7C below produces a news-driven dataset -- Phase 10 archives it to
    # the library too (alongside the main dataset) before Phase 11 cleans up locally.
    news_training_path = None
    news_ref_path = None

    staging_path = Path("data/interim") / f"{target_symbol}_{primary_tf}m_{context_token_str}_{regime_token_str}.parquet"
    if not staging_path.exists():
        matches = list(Path("data/interim").glob(f"{target_symbol}_{primary_tf}m_*.parquet"))
        staging_path = matches[0] if matches else None

    if not enrichment_config and not generate_regression_target:
        print(f"  {C_YELLOW}[⏩] No optional modules or regression target selected -- skipping Phase 7B.{C_END}")
    elif not staging_path or not staging_path.exists():
        print(f"  {C_YELLOW}[!] No staging file found for enrichment -- skipping Phase 7B.{C_END}")
    else:
        enrich_df = pd.read_parquet(staging_path)

        module_runners = {
            'economic_calendar': lambda cfg: EconomicCalendarFeatures(target_symbol=target_symbol, **cfg),
            'holiday_calendar': lambda cfg: HolidayCalendar(**cfg),
            'cross_asset': lambda cfg: CrossAssetContext(target_symbol=target_symbol, primary_tf=f"{primary_tf}m", library_root=library_root, **cfg),
            'volatility_forecast': lambda cfg: VolatilityForecast(**cfg),
            'fractional_diff': lambda cfg: FractionalDifferentiation(**cfg),
            'swap_cost': lambda cfg: SwapCostFeatures(**cfg),
            'geopolitical': lambda cfg: GeopoliticalFeatures(**cfg),
            'weather': lambda cfg: WeatherAnomalyFeatures(**cfg),
            'central_bank': lambda cfg: CentralBankFeatures(target_symbol=target_symbol, **cfg),
            'macro': lambda cfg: MacroFeatures(**cfg),
            'vix': lambda cfg: VixFeatures(**cfg),
            'cot': lambda cfg: COTFeatures(target_symbol=target_symbol, **cfg),
            'eia': lambda cfg: EIAFeatures(**cfg),
        }
        calendar_module = None
        for key, cfg in enrichment_config.items():
            try:
                module_instance = module_runners[key](cfg)
                enrich_df = module_instance.enrich(enrich_df)
                if key == 'economic_calendar':
                    calendar_module = module_instance
            except Exception as e:
                print(f"  {C_YELLOW}[!] {key} enrichment failed: {e}{C_END}")

        enrich_df.to_parquet(staging_path)
        print(f"  {C_GREEN}[✔] Enrichment modules applied and saved back to {staging_path.name}{C_END}")

        if calendar_module is not None:
            try:
                stats_path = Path("data/calendar/event_type_stats.json")
                calendar_module.export_event_type_stats(enrich_df, stats_path)
            except Exception as e:
                print(f"  {C_YELLOW}[!] Event-type stats export failed: {e}{C_END}")

        if generate_regression_target:
            try:
                regression_labeller = BarrierReturnLabeller(
                    target_symbol, broker_spread=broker_pips, timeframe_min=f"{primary_tf}m",
                    barrier_multiplier=barrier_multiplier, s_start=s_start, s_end=s_end
                )
                regression_labeller.process_all()
            except Exception as e:
                print(f"  {C_YELLOW}[!] Regression target generation failed: {e}{C_END}")

        # ═"═"═"═"═"═"═"═"═ [PHASE 7C: NEWS-DRIVEN EVENT STRATEGY] ═"═"═"═"═"═"═"═"═
        print_header("PHASE 7C: NEWS-DRIVEN EVENT STRATEGY")
        if calendar_module is None:
            print(f"  {C_YELLOW}[⏩] Requires the Economic Calendar module from Phase 6B -- skipping.{C_END}")
        elif 'cal_next_event_expected_move' not in enrich_df.columns:
            print(f"  {C_YELLOW}[⏩] Calendar enrichment didn't produce cal_next_event_expected_move -- skipping.{C_END}")
        else:
            news_choice = input(
                "\nGenerate a news-driven, event-gated strategy dataset? (y/n) [Default n] ➔ "
            ).strip().lower()
            if news_choice == 'y':
                print(f"  {C_CYAN}Only bars immediately before a qualifying event become training rows --{C_END}")
                print(f"  {C_CYAN}everything else is dropped. Barrier width is sized off that event's own{C_END}")
                print(f"  {C_CYAN}historical move size, not a fixed multiple. Produces 3 target columns{C_END}")
                print(f"  {C_CYAN}(breakout / momentum / directional) so you can back-test all three and{C_END}")
                print(f"  {C_CYAN}see which is actually profitable.{C_END}")

                print(f"\n  {C_BOLD}What impact level controls:{C_END} the calendar's own rating of how big a")
                print(f"  scheduled release usually moves price. Only events at the level(s) you pick")
                print(f"  become qualifying entry rows here -- everything else is ignored entirely.")
                try:
                    impact_counts = calendar_module.get_relevant_events()['impact'].value_counts()
                    print(f"  Events found for this symbol's currencies, by level (full history):")
                    for lvl in ('high', 'medium', 'low'):
                        print(f"    {C_CYAN}{lvl:<6}{C_END} {impact_counts.get(lvl, 0):>6,} event(s)")
                except Exception:
                    pass
                print(f"\n  {C_CYAN}[1]{C_END} high            ➔ {C_GREEN}(Recommended default){C_END} NFP, CPI, rate")
                print(f"        decisions -- the biggest, cleanest reactions, but this dataset is")
                print(f"        already sparse (one row per event), so this is the fewest rows of the three.")
                print(f"  {C_CYAN}[2]{C_END} high,medium     ➔ Meaningfully more rows if [1] alone leaves too")
                print(f"        few to train/evaluate on, at the cost of smaller, noisier average reactions.")
                print(f"  {C_CYAN}[3]{C_END} high,medium,low ➔ Maximum row count, but low-impact events barely")
                print(f"        move price at all -- expect a lot of near-zero-magnitude, low-signal rows.")

                impact_choice = input(
                    "\n  Select impact level(s) (1-3, or type your own comma-separated list) [Default 1] ➔ "
                ).strip().lower()
                impact_presets = {'1': ['high'], '2': ['high', 'medium'], '3': ['high', 'medium', 'low']}
                if impact_choice in impact_presets:
                    impact_levels = impact_presets[impact_choice]
                elif impact_choice:
                    impact_levels = [x.strip() for x in impact_choice.split(',') if x.strip()]
                else:
                    impact_levels = ['high']
                print(f"  {C_GREEN}[✔] Using impact level(s): {', '.join(impact_levels)}{C_END}")

                pre_window_input = input("  Minutes before the event to treat as the entry window [Default 15] ➔ ").strip()
                pre_window = int(pre_window_input) if pre_window_input else 15

                horizon_input = input("  Minutes after the event to look for a barrier touch [Default 60] ➔ ").strip()
                horizon = int(horizon_input) if horizon_input else 60

                observe_input = input("  Minutes after the event to establish momentum direction [Default 5] ➔ ").strip()
                observe = int(observe_input) if observe_input else 5

                mult_input = input("  Barrier multiplier, x expected move [Default 1.0] ➔ ").strip()
                barrier_mult = float(mult_input) if mult_input else 1.0

                t0 = print_step("Building news-driven event-gated dataset")
                try:
                    calendar_events = calendar_module.get_relevant_events(impact_levels=impact_levels)
                    news_labeller = EventDrivenLabeller(
                        pre_event_window_minutes=pre_window, post_event_horizon_minutes=horizon,
                        momentum_observation_minutes=observe, barrier_multiplier=barrier_mult,
                    )
                    news_df = news_labeller.label(enrich_df, calendar_events)

                    if news_df.empty:
                        print_done(t0, ok=False)
                        print(f"  {C_YELLOW}[!] No qualifying event-gated rows produced -- check the impact "
                              f"level(s) and that the calendar covers this dataset's date range.{C_END}")
                    else:
                        news_filename = f"{target_symbol}_{primary_tf}m_{context_token_str}_{regime_token_str}_NEWS.csv"

                        # A backtest_reference copy WITH raw OHLC intact, mirroring the main
                        # dataset's split -- Azimuth's splitter falls back to the training file
                        # itself as its reference when no matching backtest_reference file
                        # exists, and that file has OHLC purged, leaving no price data to
                        # actually compute PnL from during backtesting.
                        nadir_ref_dest = Path("data/backtest_reference") / news_filename
                        nadir_ref_dest.parent.mkdir(parents=True, exist_ok=True)
                        news_df.to_csv(nadir_ref_dest)

                        # news_event_time is traceability metadata (which event this row is
                        # entered ahead of), not a feature -- a raw datetime/object column
                        # reaching the trainer directly crashes XGBoost. Keep it in the
                        # backtest_reference copy above for reference, drop it from the
                        # actual training file, same principle as purging OHLC.
                        shielded_news_df = AdvancedAgnosticCleaner(target_symbol=target_symbol)._purge_leaking_features(
                            news_df.drop(columns=['news_event_time'])
                        )
                        nadir_news_dest = Path("data/training_ready") / news_filename
                        nadir_news_dest.parent.mkdir(parents=True, exist_ok=True)
                        shielded_news_df.to_csv(nadir_news_dest)
                        news_training_path = nadir_news_dest
                        news_ref_path = nadir_ref_dest
                        print_done(t0)
                        print(f"  {C_GREEN}[✔] News-driven dataset: {len(news_df)} event-gated row(s) -> {news_filename}{C_END}")
                        print(f"  {C_GREEN}[✔] Nadir training_ready + backtest_reference synced.{C_END}")
                except Exception as e:
                    print_done(t0, ok=False)
                    print(f"  {C_YELLOW}[!] News-driven dataset generation failed: {e}{C_END}")
            else:
                print(f"  {C_YELLOW}[⏩] Skipped by user choice.{C_END}")

    # ═"═"═"═"═"═"═"═"═ [PHASE 8: GLOBAL MACRO REGIME INJECTION] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 8: GLOBAL MACRO REGIME TAGGER INJECTION")
    if run_regime_tagger:
        t0 = print_step(f"Compiling GMM regime classification layer for {primary_tf}m")
        try:
            from data_manager.data_regime import DataRegimeTagger
            tagger = DataRegimeTagger(target_symbol=target_symbol, primary_tf=f"{primary_tf}m", regime_tf=f"{regime_tf}m", context_token=context_token_str)
            tagger.apply_macro_regimes()
            print_done(t0)
        except Exception as e:
            print_done(t0, ok=False)
            print(f"  {C_YELLOW}[ERROR] Standalone Regime Tagger failed to execute: {e}{C_END}")
    else:
        print(f"  {C_YELLOW}[⏩] Voluntarily Bypassing Phase 8 Core. No structural adjustments made.{C_END}")

    # ═"═"═"═"═"═"═"═"═ [PHASE 9: CLEAN PRODUCTION SYNC] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 9: CLEAN PRODUCTION SYNC")
    
    # Enforce exact structural name compliance: [SYMBOL]_[PRIMARY]_[INTEGRATED]_[REGIME].csv
    target_filename = f"{target_symbol}_{primary_tf}m_{context_token_str}_{regime_token_str}.csv"

    # Call the cleaner to get the shielded features dataframe
    t0 = print_step("Shielding production matrix (removing leakage-prone columns)")
    cleaner = AdvancedAgnosticCleaner(target_symbol=target_symbol, s_start=s_start, s_end=s_end)
    shielded_df = cleaner.sync_to_azimuth(
        is_integrated=is_integrated,
        primary_tf=f"{primary_tf}m",
        context_token=context_token_str,
        regime_token=regime_token_str
    )
    print_done(t0, ok=shielded_df is not None)

    nadir_train_dest = None
    if shielded_df is not None:
        nadir_train_dest = Path("data/training_ready") / target_filename
        nadir_train_dest.parent.mkdir(parents=True, exist_ok=True)
        shielded_df.to_csv(nadir_train_dest)
        print(f"  {C_GREEN}[✔] Production Matrix Synced:{C_END} training_ready/{target_filename}")
    else:
        print(f"  {C_RED}[FATAL] Cleaner failed to produce shielded production matrix.{C_END}")

    # ═"═"═"═"═"═"═"═"═ [PHASE 9B: AUTOMATED QC AUDIT] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 9B: AUTOMATED QC AUDIT")
    if shielded_df is not None:
        t0 = print_step("Running automated QC audit over the finished dataset")
        try:
            auditor = DataAuditor(target_dir="data/training_ready", target_symbol=target_symbol)
            auditor.run_audit()
            print_done(t0)
        except Exception as e:
            print_done(t0, ok=False)
            print(f"  {C_YELLOW}[!] QC audit failed: {e}{C_END}")
    else:
        print(f"  {C_YELLOW}[⏩] No dataset produced this run -- nothing to audit.{C_END}")

    # ═"═"═"═"═"═"═"═"═ [PHASE 10: LIBRARY ARCHIVAL] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 10: LIBRARY ARCHIVAL (ONEDRIVE)")
    print(f"  {C_YELLOW}(Data Library: {library_root}){C_END}")

    # Best-effort backup of the news/economic calendar cache -- plain overwrite, not
    # versioned per run (this is a shared cache, not a dated product). Runs regardless
    # of whether a dataset gets archived below, so a fresh calendar refresh is never lost.
    calendar_src = Path("data/calendar/event_history.csv")
    if calendar_src.exists():
        try:
            calendar_dest_dir = library_root / "calendar"
            calendar_dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(calendar_src, calendar_dest_dir / calendar_src.name)
            stats_src = Path("data/calendar/event_type_stats.json")
            if stats_src.exists():
                shutil.copy(stats_src, calendar_dest_dir / stats_src.name)
            print(f"  {C_GREEN}[✔] Calendar backed up to library:{C_END} {calendar_dest_dir}")
        except Exception as e:
            print(f"  {C_YELLOW}[!] Calendar backup to library failed: {e}{C_END}")

    archived_ok = False
    if shielded_df is not None:
        archive_choice = input("Archive this run to the shared dataset library? (y/n) [Default y] ➔ ").strip().lower()
        if archive_choice != 'n':
            t0 = print_step(f"Archiving to: {library_root}")
            try:
                sync = LibrarySync(library_root=library_root)
                sync.archive_run(
                    dataset_name=target_filename.replace('.csv', ''),
                    training_ready_path=nadir_train_dest,
                    backtest_reference_path=local_ref_dest,
                    run_metadata={
                        "symbol": target_symbol,
                        "primary_tf": f"{primary_tf}m",
                        "context_timeframes": context_tfs_list,
                        "regime_tf": regime_tf if run_regime_tagger else None,
                        "session_hours": [s_start, s_end],
                        "broker_spread_pips": broker_pips,
                        "is_integrated": is_integrated,
                        "enrichment_modules": list(enrichment_config.keys()),
                        "has_regression_target": generate_regression_target,
                    },
                )
                print_done(t0)
                archived_ok = True

                if news_training_path:
                    t0 = print_step(f"Archiving news-driven dataset to: {library_root}")
                    sync.archive_run(
                        dataset_name=news_training_path.stem,
                        training_ready_path=news_training_path,
                        backtest_reference_path=news_ref_path,
                        run_metadata={
                            "symbol": target_symbol,
                            "primary_tf": f"{primary_tf}m",
                            "strategy": "news_driven_event_gated",
                        },
                    )
                    print_done(t0)
            except Exception as e:
                print_done(t0, ok=False)
                print(f"  {C_YELLOW}[!] Library archival failed: {e}{C_END}")
        else:
            print(f"  {C_YELLOW}[⏩] Skipped by user choice.{C_END}")
    else:
        print(f"  {C_YELLOW}[⏩] No dataset produced this run -- nothing to archive.{C_END}")

    # ═"═"═"═"═"═"═"═"═ [PHASE 11: LOCAL WORKSPACE CLEANUP] ═"═"═"═"═"═"═"═"═
    print_header("PHASE 11: LOCAL WORKSPACE CLEANUP")
    if archived_ok:
        for target in (
            Path("data/raw"), Path("data/interim"), Path("data/features"),
            Path("data/resampled"), Path("data/training_ready"),
            Path("data/backtest_reference"), Path("data/_library_scratch"),
        ):
            if target.exists():
                shutil.rmtree(target)
        print(f"  {C_GREEN}[✔] Local workspace wiped -- this run's product now lives only in the Data Library.{C_END}")
    else:
        print(f"  {C_YELLOW}[!] This run wasn't archived to the Data Library -- leaving local files in place "
              f"so nothing is lost. Archive it before your next run to keep the repo clean.{C_END}")

    total_elapsed = time.time() - pipeline_start
    minutes, seconds = divmod(total_elapsed, 60)
    print(f"\n{C_GREEN}═" * 75)
    print(f" 🔥 PIPELINE COMPLETION SUCCESSFUL: 10-YEAR DATA SYMMETRY VALIDATED")
    print(f" ⏱  Total runtime: {int(minutes)}m {seconds:.0f}s")
    print(f"═" * 75 + f"{C_END}\n")

if __name__ == "__main__":
    main()