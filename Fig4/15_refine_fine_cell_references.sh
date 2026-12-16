#!/usr/bin/env bash
# Add audited sorted-cell references; preserve all previous comparisons and Figure 4.
set -Eeuo pipefail
FIG4_FINE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FIG4_FINE_PYTHON="${FIG4_BASE_PYTHON:-$FIG4_FINE_ROOT/env/bin/python}"
if [[ "${1:-}" == "--incremental" ]]; then
  shift
  exec bash "$FIG4_FINE_ROOT/16_update_blood_training.sh" "$@"
fi
FIG4_FINE_OUTPUT="${1:-$FIG4_FINE_ROOT/blood_menet/fine_reference_expansion_20261125}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "${1:-}" == "--render-only" ]]; then
  shift
  FIG4_FINE_OUTPUT="${1:-$FIG4_FINE_ROOT/blood_menet/fine_reference_expansion_20261125}"
  exec "$FIG4_FINE_PYTHON" -u "$FIG4_FINE_ROOT/blood_menet/scripts/45_assess_fine_reference_expansion.py" --output "$FIG4_FINE_OUTPUT" --render-only
fi
mkdir -p "$FIG4_FINE_OUTPUT/logs"
"$FIG4_FINE_PYTHON" -m unittest discover -s "$FIG4_FINE_ROOT/tests" -p test_fine_reference_admission.py
"$FIG4_FINE_PYTHON" -u "$FIG4_FINE_ROOT/blood_menet/scripts/43_prepare_fine_cell_references.py" --output "$FIG4_FINE_OUTPUT"
"$FIG4_FINE_PYTHON" -u "$FIG4_FINE_ROOT/blood_menet/scripts/44_train_fine_reference_expansion.py" --output "$FIG4_FINE_OUTPUT" 2>&1 | tee "$FIG4_FINE_OUTPUT/logs/fine_training.log"
"$FIG4_FINE_PYTHON" -u "$FIG4_FINE_ROOT/blood_menet/scripts/45_assess_fine_reference_expansion.py" --output "$FIG4_FINE_OUTPUT"
