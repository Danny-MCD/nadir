import json
from pathlib import Path


def find_data_library_root(repo_root=None):
    """Locate the shared DAI-DataLibrary folder (OneDrive-synced) for this repo.

    Prefers a sibling folder next to the repo set (for example, ../DAI-DataLibrary)
    and then falls back to any OneDrive* folder under the user's home directory.
    Returns a Path to the discovered root or None if nothing is present.
    """
    repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[3]
    candidates = []

    if repo_root:
        candidates.append(Path(repo_root).parent / "DAI-DataLibrary")
    try:
        for entry in Path.home().glob("OneDrive*"):
            if entry.is_dir():
                candidates.append(entry / "DAI-DataLibrary")
    except Exception:
        pass

    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _config_path():
    return Path(__file__).resolve().parents[3] / ".nadir_local_config.json"


def load_local_setting(key, default=None):
    """Reads one value from this machine's local, gitignored config file.
    Every PC running NADIR keeps its own copy -- a OneDrive path on a work
    laptop and a home PC will legitimately differ, so this is never
    committed or shared, just remembered locally after the first prompt."""
    path = _config_path()
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return default
    return data.get(key, default)


def save_local_setting(key, value):
    path = _config_path()
    data = {}
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            data = {}
    data[key] = value
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
