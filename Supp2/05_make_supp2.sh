#!/usr/bin/env bash
set -Eeuo pipefail
SUPP2_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
SUPP2_PYTHON=${FIGURE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/bin/python}
"$SUPP2_PYTHON" "$SUPP2_ROOT/scripts/run_stage.py" render "$@"
exec bash "$SUPP2_ROOT/../run_settings/paper_figures/export.sh" Supp2
