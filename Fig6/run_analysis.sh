#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p Fig6/source_data
Fig4/env/bin/python Fig1/scripts/lib/relative_cna.py
for stage in case_models loci cytometry slides case_evidence case_statistics centered_reads marker_maps; do
    Fig4/env/bin/python "Fig6/scripts/$stage.py"
done
"${CELLPOSE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/envs/cellpose_env/bin/python}" Fig6/scripts/segment_dapi.py
Fig4/env/bin/python Fig6/scripts/quantify_stains.py
"${CELLPOSE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/envs/cellpose_env/bin/python}" Fig6/scripts/marrow_tiles.py
Fig4/env/bin/python Fig6/scripts/marrow_signals.py
