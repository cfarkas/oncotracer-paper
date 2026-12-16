#!/usr/bin/env bash
set -Eeuo pipefail
FIG2_STEP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
FIG2_PYTHON=${FIGURE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/bin/python}
"$FIG2_PYTHON" "$FIG2_STEP_ROOT/scripts/fig2.py" render "$@"
exec bash "$FIG2_STEP_ROOT/../run_settings/paper_figures/export.sh" Fig2
