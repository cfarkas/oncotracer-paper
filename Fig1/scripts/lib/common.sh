#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/.." && pwd)
PAPER_ROOT=${PAPER_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}
FIGURE_PYTHON=${FIGURE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/bin/python}
export PAPER_ROOT FIGURE_PYTHON
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
