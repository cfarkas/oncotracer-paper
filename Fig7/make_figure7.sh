#!/usr/bin/env bash
# Redraw from the frozen tables without opening any patient BAMs or using the network.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p Fig7/provenance Fig7/subpanels
if [[ ! -f "${FIG7_OUTPUT:-Fig7}/source_data/monocyte_rna.tsv" ]]; then
    Fig4/env/bin/python Fig7/scripts/monocyte_rna.py
fi
Fig4/env/bin/python Fig7/scripts/figure.py
pdf_python=${FIGURE_PDF_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python}
"$pdf_python" Fig7/scripts/export_panels.py
python Fig7/scripts/report.py
