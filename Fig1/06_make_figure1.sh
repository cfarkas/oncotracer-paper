#!/usr/bin/env bash
set -Eeuo pipefail
FIG1_STEP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PAPER_ROOT=$(cd -- "$FIG1_STEP_ROOT/.." && pwd)
source "$FIG1_STEP_ROOT/scripts/lib/common.sh"
cd -- "$PAPER_ROOT"
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/relative_cna.py"
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/make_figure1.py"
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/cns_revision_report.py"
bash "$FIG1_STEP_ROOT/../run_settings/paper_figures/export.sh" Fig1
