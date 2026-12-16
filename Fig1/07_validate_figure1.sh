#!/usr/bin/env bash
set -Eeuo pipefail
FIG1_STEP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PAPER_ROOT=$(cd -- "$FIG1_STEP_ROOT/.." && pwd)
source "$FIG1_STEP_ROOT/scripts/lib/common.sh"
cd -- "$PAPER_ROOT"
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/validate_figure1.py"
"$FIGURE_PYTHON" -m unittest discover -s "$SCRIPT_DIR/tests" -p 'test_*.py' > analyses/Fig1/reproduction_regression_tests.log 2>&1
LocalDisk66e19dbc80814b23/anaconda3/envs/sturgeon_py39/bin/python -m unittest discover -s "$SCRIPT_DIR/tests" -p 'test_sturgeon_stream.py' > analyses/Fig1/reproduction_sturgeon_tests.log 2>&1
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/record_figure1_reproduction.py" "${1:---verify-only}"
