import json
import re
import shutil
import socket
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd


class LibrarySync:
    """
    Archives one completed NADIR run into a versioned, timestamped folder
    inside a shared library path (an OneDrive-synced folder, typically), so
    running the pipeline on multiple PCs builds up a shared dataset history
    instead of each machine silently overwriting the same fixed output path.

    Never writes directly into the synced folder mid-build: everything is
    assembled in a local scratch folder first, then moved into place as the
    very last step, so a sync client never uploads a half-written file.

    This is purely additive -- it doesn't change how Azimuth consumes the
    current training_ready file (that direct copy keeps working exactly as
    before). The library is the historical record and the cross-PC sync
    point, not a replacement for the existing hand-off.

    library_root is the top of the shared DAI Data Library (the same path
    saved as "library_root" in .nadir_local_config.json / entered at the
    Phase 10 prompt). NADIR's datasets live under its "datasets/"
    subfolder -- siblings "models/", "test_results/", and "eas/" hold the
    equivalent archives from Azimuth and Zenith, so the library reads as
    one organised tree instead of everything dumped at the root.
    """

    def __init__(self, library_root, repo_root=None):
        self.library_root = Path(library_root) / "datasets"
        self.repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[3]
        self.machine_name = socket.gethostname()

    def _git_commit_hash(self):
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=self.repo_root,
                capture_output=True, text=True, timeout=5,
            )
            return result.stdout.strip() if result.returncode == 0 else None
        except Exception:
            return None

    @staticmethod
    def _target_columns_caveat(df):
        """Flags the target-shopping risk directly in the manifest when the
        dataset carries multiple near-identical classification thresholds
        (target_70..target_95): they share the same look-ahead window and
        stop-loss distance, so training against several and keeping
        whichever backtests best is a multiple-comparisons risk, not
        evidence of a real edge. Data-driven -- only fires when more than
        one threshold target is actually present, not hardcoded to assume
        all six always exist."""
        threshold_targets = sorted(
            (c for c in df.columns if re.fullmatch(r'target_\d+', c)),
            key=lambda c: int(c.split('_')[1]),
        )
        if len(threshold_targets) <= 1:
            return None

        note = (
            f"This dataset includes {len(threshold_targets)} independent take-profit-threshold "
            f"classification targets ({', '.join(threshold_targets)}), all sharing the same forward "
            f"look-ahead window and stop-loss distance -- only the take-profit barrier width differs. "
            f"Training against several and keeping whichever backtests best is a multiple-comparisons "
            f"risk dressed as model selection, not genuine evidence of edge (see Azimuth's Deflated "
            f"Sharpe Ratio tool). Pick a target based on the strategy's risk/reward profile before "
            f"looking at backtest results, not after."
        )
        if 'target_agnostic' in df.columns:
            note += " target_agnostic is just an alias for target_70, not a 7th independent target."
        if 'target_return' in df.columns:
            note += (" target_return (continuous, ATR-normalized) doesn't carry this risk on its own "
                      "-- it's a single target, not a menu to shop across.")
        return note

    def archive_run(self, dataset_name, training_ready_path, backtest_reference_path=None, run_metadata=None):
        """dataset_name is the existing 4-slot stem, e.g. EURUSD_3m_11-26m_60m --
        the run folder becomes {dataset_name}__{timestamp}_{machine}, so the
        library stays readable using the same convention already in place."""
        training_ready_path = Path(training_ready_path)
        if not training_ready_path.exists():
            raise FileNotFoundError(f"[Library Sync] training_ready file not found: {training_ready_path}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{dataset_name}__{timestamp}_{self.machine_name}"

        # A full pipeline run takes minutes, so a same-second collision is
        # only realistic in rapid back-to-back testing -- guard against it
        # anyway rather than leave a latent crash on the (unlikely) day it happens.
        suffix = 2
        base_run_id = run_id
        while (self.library_root / run_id).exists():
            run_id = f"{base_run_id}_{suffix}"
            suffix += 1

        scratch_dir = self.repo_root / "data" / "_library_scratch" / run_id
        scratch_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy(training_ready_path, scratch_dir / "training_ready.csv")
        if backtest_reference_path and Path(backtest_reference_path).exists():
            shutil.copy(backtest_reference_path, scratch_dir / "backtest_reference.csv")

        df = pd.read_csv(training_ready_path, index_col=0, parse_dates=True)
        manifest = dict(run_metadata or {})
        manifest.update({
            "dataset_name": dataset_name,
            "run_id": run_id,
            "machine": self.machine_name,
            "created_at": datetime.now().isoformat(),
            "nadir_commit": self._git_commit_hash(),
            "row_count": len(df),
            "date_range": [str(df.index.min()), str(df.index.max())],
            "n_regimes_detected": int(df['market_regime'].nunique()) if 'market_regime' in df.columns else None,
        })
        target_caveat = self._target_columns_caveat(df)
        if target_caveat:
            manifest["target_columns_caveat"] = target_caveat

        with open(scratch_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=4, default=str)

        self.library_root.mkdir(parents=True, exist_ok=True)
        final_dir = self.library_root / run_id
        shutil.move(str(scratch_dir), str(final_dir))

        self._append_to_index(manifest)
        print(f"    [✔] Archived to library: {final_dir}")
        return final_dir

    def _append_to_index(self, manifest):
        index_path = self.library_root / "library_index.json"
        index = []
        if index_path.exists():
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    index = json.load(f)
            except (json.JSONDecodeError, OSError):
                index = []
        index.append({
            "run_id": manifest["run_id"],
            "dataset_name": manifest.get("dataset_name"),
            "symbol": manifest.get("symbol"),
            "created_at": manifest["created_at"],
            "machine": manifest["machine"],
            "row_count": manifest["row_count"],
            "n_regimes_detected": manifest.get("n_regimes_detected"),
        })
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=4, default=str)
