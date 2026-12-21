#!/usr/bin/env bash
# Work from the study exports and the four pooled runs for Figure 7.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
src=run_settings/paper_figures
Fig4/env/bin/python "$src/supplementary_tables.py"
LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python "$src/supplement_pdf.py"
# Prepare all publication numbers and check the pooled sources before typesetting.
python "$src/publication_figures.py"
Fig4/env/bin/python "$src/format_bioinformatics.py"
python "$src/dossier.py" current
bash "$src/build_journals.sh"
