#!/usr/bin/env bash
set -Eeuo pipefail
SUPP1_STEP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUPP1_STEP_PYTHON=${FIGURE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/bin/python}
cd -- "$SUPP1_STEP_ROOT"
export PYTHONDONTWRITEBYTECODE=1
exec "$SUPP1_STEP_PYTHON" -u scripts/lib/validate_strong_fusion_figure.py
