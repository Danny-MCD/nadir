import shutil
import os
from pathlib import Path

def get_project_root():
    """Identifies the Nadir repository root."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if parent.name == "The-DAI-NADIR": return parent
    return Path.cwd()

def cleanup_nadir():
    root = get_project_root()
    
    # 🏛️ Expanded Purge List based on your file explorer
    # We target every interim stage of the pipeline
    purge_folders = [
        root / "data" / "features",
        root / "data" / "interim",
        root / "data" / "targets",
        root / "data" / "resampled",
        root / "data" / "training_ready",
        root / "data" / "vault",
        root / "data" / "backtest_reference"
    ]
    
    print("\n" + "="*50)
    print("🧹 NADIR DEEP-CLEAN INITIATED")
    print("="*50)
    
    for folder in purge_folders:
        if folder.exists():
            # Get count of items to be deleted for the log
            file_count = len(list(folder.rglob('*')))
            print(f"🗑️  Purging: data/{folder.name} ({file_count} items)...")
            
            # Recursive delete
            shutil.rmtree(folder)
            
            # Recreate empty directory for the next run
            folder.mkdir(parents=True, exist_ok=True)
        else:
            print(f"⏩ Skipping: data/{folder.name} (Not found)")

    # 🧹 Root File Cleanup (Any loose CSVs/Logs in Nadir root)
    # This prevents 'cleaned_EURUSD_M1.csv' or similar from lingering
    for item in root.iterdir():
        if item.is_file():
            if item.suffix in [".csv", ".log", ".png"] and "requirements" not in item.name:
                item.unlink()
                print(f"🗑️  Removed root clutter: {item.name}")

    print("\n" + "="*50)
    print("✨ NADIR FULL PURGE COMPLETE")
    print("Raw source data remains safe.")
    print("="*50)

if __name__ == "__main__":
    confirm = input("⚠️ This will wipe ALL interim data folders in NADIR. Proceed? (y/n): ")
    if confirm.lower() == 'y':
        cleanup_nadir()
    else:
        print("❌ Operation cancelled.")