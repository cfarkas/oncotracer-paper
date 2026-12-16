#!/usr/bin/env bash
set -Eeuo pipefail
FIG1_STEP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PAPER_ROOT=$(cd -- "$FIG1_STEP_ROOT/.." && pwd)
source "$FIG1_STEP_ROOT/scripts/lib/common.sh"
cd -- "$PAPER_ROOT"
bash "$SCRIPT_DIR/06_analyze_methylation.sh" --source current
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/ont_score_recalculation_report.py"
