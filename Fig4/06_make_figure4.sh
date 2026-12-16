#!/usr/bin/env bash
set -Eeuo pipefail
# Render principal A–G and the single-page Supplementary Figures 3 and 4.
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cns_fine/analyze.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/read_attention/calibrate_blood.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/read_attention/score.py"
bash "$FIG4_ROOT/05_assess_plasma_menet.sh"
bash "$FIG4_ROOT/../Fig1/06_make_figure1.sh"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/05_prepare_blood_update.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/06_render.py" "$@"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/compare_nanomix_menet.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/../Supp3/scripts/06_render.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/../run_settings/paper_figures/supplementary_tables.py"
