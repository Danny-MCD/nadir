#!/bin/bash
# Runs nadir_orchestrator.py three times back to back, piping each
# nadir_runN_inputs.txt in as the answers to its interactive prompts.
#
# WARNING: the inputs are positional menu answers (asset class index, symbol
# index, ...). Those indexes follow the alphabetical folder listing of the
# Data Library's raw/ folder, so adding a new asset class or symbol folder
# shifts them -- check each inputs file against the current menus before use.
set -x
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../.." || exit 1

cleanup() {
  rm -rf data/raw data/interim data/features data/resampled data/training_ready data/backtest_reference data/_library_scratch
}

cleanup
echo "=== RUN 1 (3,9,27) starting: $(date) ==="
./.venv/Scripts/python.exe python/src/data_manager/nadir_orchestrator.py < "$SCRIPT_DIR/nadir_run1_inputs.txt" > "$SCRIPT_DIR/nadir_run1.log" 2>&1
echo "=== RUN 1 finished: $(date), exit=$? ==="

cleanup
echo "=== RUN 2 (4,16,64) starting: $(date) ==="
./.venv/Scripts/python.exe python/src/data_manager/nadir_orchestrator.py < "$SCRIPT_DIR/nadir_run2_inputs.txt" > "$SCRIPT_DIR/nadir_run2.log" 2>&1
echo "=== RUN 2 finished: $(date), exit=$? ==="

cleanup
echo "=== RUN 3 (5,15,60) starting: $(date) ==="
./.venv/Scripts/python.exe python/src/data_manager/nadir_orchestrator.py < "$SCRIPT_DIR/nadir_run3_inputs.txt" > "$SCRIPT_DIR/nadir_run3.log" 2>&1
echo "=== RUN 3 finished: $(date), exit=$? ==="

echo "=== ALL THREE BUILDS COMPLETE ==="
