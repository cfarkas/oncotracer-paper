#!/usr/bin/env bash
# Redraw with no network or access to clinical files. Use --analyze for the private rebuild.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
mkdir -p Fig8/{work,subpanels,provenance}
python_bin=Fig4/env/bin/python
pdf_python=${FIGURE_PDF_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python}
if [[ $# == 1 && "$1" == --analyze ]]; then
    for step in prepare predict contrasts followup audit cell_states marker_cpg genomic_context context_contrasts linked_cpg subtype explain_subtype subtype_sensitivity; do
        "$python_bin" "Fig8/composition/$step.py"
    done
    for step in references marrow score challenge factors display comparisons; do
        "$python_bin" "Fig8/malignant/$step.py"
    done
elif [[ $# != 0 ]]; then
    echo "Usage: bash Fig8/make_figure8.sh [--analyze]" >&2
    exit 2
fi
"$python_bin" Fig8/composition/check.py
"$python_bin" Fig8/malignant/check.py
"$python_bin" Fig8/scripts/results.py
"$python_bin" Fig8/malignant/plate.py
"$pdf_python" run_settings/paper_figures/export_profile_panels.py Fig8
"$python_bin" Fig8/scripts/report.py
"$python_bin" Fig8/composition/site_view.py
"$python_bin" run_settings/paper_figures/verify_profile_outputs.py Fig8
