#!/usr/bin/env bash
set -Eeuo pipefail
FIG1_STEP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PAPER_ROOT=$(cd -- "$FIG1_STEP_ROOT/.." && pwd)
source "$FIG1_STEP_ROOT/scripts/lib/common.sh"
cd -- "$PAPER_ROOT"
FIG1_STEP_MODE=${1:---verify-only}
if [[ "$FIG1_STEP_MODE" == --resume ]]; then
  "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/run_cns_correction.py" --workers 3 --threads 8
fi
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/use_corrected_cns.py"
FIG1_REUSE_FLAGS=()
if [[ "$FIG1_STEP_MODE" != --resume ]]; then FIG1_REUSE_FLAGS+=(--reuse-only); fi
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/run_marlin_correction.py" --workers 2 "${FIG1_REUSE_FLAGS[@]}"
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/recheck_sturgeon_scores.py" --workers 3 "${FIG1_REUSE_FLAGS[@]}"
