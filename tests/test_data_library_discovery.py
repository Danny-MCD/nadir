from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from utils.local_settings import find_data_library_root


def test_find_data_library_root_prefers_repo_sibling(monkeypatch, tmp_path):
    repo_root = tmp_path / "The-DAI-NADIR"
    repo_root.mkdir()
    expected = tmp_path / "DAI-DataLibrary"
    expected.mkdir()

    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert find_data_library_root(repo_root) == expected


def test_find_data_library_root_falls_back_to_onedrive(monkeypatch, tmp_path):
    repo_root = tmp_path / "The-DAI-NADIR"
    repo_root.mkdir()
    expected = tmp_path / "OneDrive - Example" / "DAI-DataLibrary"
    expected.mkdir(parents=True)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert find_data_library_root(repo_root) == expected
