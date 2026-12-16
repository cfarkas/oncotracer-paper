#!/usr/bin/env bash
set -Eeuo pipefail
SUPP2_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
SUPP2_PYTHON=${FIGURE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/bin/python}
exec 8>"$SUPP2_ROOT/.candidate_scan.lock"
flock 8
exec "$SUPP2_PYTHON" "$SUPP2_ROOT/scripts/run_stage.py" candidates "$@"
