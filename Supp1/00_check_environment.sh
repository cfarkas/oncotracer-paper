#!/usr/bin/env bash
set -Eeuo pipefail
SUPP1_STEP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUPP1_STEP_PYTHON=${FIGURE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/bin/python}
cd -- "$SUPP1_STEP_ROOT"
export PYTHONDONTWRITEBYTECODE=1
"$SUPP1_STEP_PYTHON" -c 'import matplotlib,pysam,Bio,PIL,openpyxl,tqdm; print("Supplementary Figure 1 dependencies available")'
command -v pdfinfo >/dev/null
command -v pdftotext >/dev/null
"$SUPP1_STEP_PYTHON" -m unittest discover -s tests -p 'test_*.py' -v
"$SUPP1_STEP_PYTHON" -m unittest discover -s scripts/tests -p 'test_*.py' -v
