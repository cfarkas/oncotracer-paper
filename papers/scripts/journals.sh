#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
V=LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python
src=papers/edition/run_settings/paper_figures
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python papers/scripts/edit.py
"$V" "$src/supplement_pdf.py" >papers/logs/supplement.log 2>&1
python "$src/journal_assets.py" >>papers/logs/supplement.log 2>&1
python "$src/format_bioinformatics.py" >papers/logs/master.log 2>&1
python "$src/format_journals.py" GB >papers/logs/gb.log 2>&1
python "$src/genome_research.py" >papers/logs/gr.log 2>&1
"$V" papers/scripts/packages.py prepare
"$V" "$src/verify_journals.py" >papers/logs/verify.log 2>&1
tail -n 2 papers/logs/verify.log
"$V" papers/scripts/packages.py publish
python run_settings/paper_figures/dossier.py current
python run_settings/paper_figures/verify_publication.py --current >papers/logs/publication.log 2>&1
tail -n 1 papers/logs/publication.log
