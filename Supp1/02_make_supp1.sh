#!/usr/bin/env bash
set -Eeuo pipefail
SUPP1_STEP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUPP1_STEP_PYTHON=${FIGURE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/bin/python}
cd -- "$SUPP1_STEP_ROOT"
export PYTHONDONTWRITEBYTECODE=1
ionice -c 3 nice -n 15 "$SUPP1_STEP_PYTHON" -u scripts/lib/plot_strong_fusions.py
exec bash "$SUPP1_STEP_ROOT/../run_settings/paper_figures/export.sh" Supp1
