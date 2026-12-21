#!/usr/bin/env bash
# Rebuild the three active journal packages after updating the study text and artwork.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
pdf_python=LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python
src=run_settings/paper_figures
python "$src/publication_figures.py"
python "$src/verify_publication.py" --current
python "$src/table_workbook.py"
Fig4/env/bin/python analyses/clinical_associations/scripts/verify.py
Fig4/env/bin/python "$src/fluorescence_report.py"
python "$src/journal_assets.py"
python "$src/format_journals.py" GB
python "$src/genome_research.py"
python "$src/journal_review.py"
"$pdf_python" "$src/verify_journals.py"
"$pdf_python" "$src/audit_symbols.py"
"$pdf_python" "$src/verify_edition.py"
python "$src/sync_manuscripts.py"
