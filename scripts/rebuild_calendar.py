"""Build or rebuild data/calendar/event_history.csv (optional -- only the
Economic Calendar enrichment module uses it).

Downloads a ~65 MB archive and fetches Forex Factory's calendar pages from
April 2025 to today, ~2 s apart, so it takes roughly 5-10 minutes. The result
is validated against known release times and only replaces the existing file
if every check passes. See python/src/data_manager/calendar_builder.py.

Usage (from the repo root):
    python scripts/rebuild_calendar.py [--archive PATH] [--gap-start YYYY-MM-DD] [--dry-run]

--archive    local copy of the Hugging Face archive CSV (otherwise downloaded)
--dry-run    build and validate into data/calendar/_rebuild.csv, don't replace
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python" / "src" / "data_manager"))

from calendar_builder import DEFAULT_GAP_START, build_calendar  # noqa: E402

TARGET = REPO_ROOT / "data" / "calendar" / "event_history.csv"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--archive", help="local copy of the archive CSV")
    ap.add_argument("--gap-start", default=DEFAULT_GAP_START,
                    help="first week to fetch after the archive (default overlaps its last week)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ok = build_calendar(TARGET, args.archive, args.gap_start, args.dry_run)
    return 0 if ok else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
