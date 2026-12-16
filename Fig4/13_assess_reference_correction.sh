#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_CORRECTION_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FIG4_CORRECTION_OUTPUT="$FIG4_CORRECTION_ROOT/blood_menet/reference_correction_20261124"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) FIG4_CORRECTION_OUTPUT="$2"; shift 2;;
    *) echo "Usage: $0 [--output /full/path/to/new/experiment]" >&2; exit 2;;
  esac
done
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
FIG4_CORRECTION_PYTHON="${FIG4_BASE_PYTHON:-$FIG4_CORRECTION_ROOT/env/bin/python}"
if [[ ! -f "$FIG4_CORRECTION_OUTPUT/completed.json" ]]; then
  "$FIG4_CORRECTION_PYTHON" -u "$FIG4_CORRECTION_ROOT/blood_menet/scripts/33_assess_reference_correction.py" --output "$FIG4_CORRECTION_OUTPUT" --threads 4
fi
if [[ ! -f "$FIG4_CORRECTION_OUTPUT/erythroid_challenge/assessment.json" ]]; then
  "$FIG4_CORRECTION_PYTHON" -u "$FIG4_CORRECTION_ROOT/blood_menet/scripts/34_validate_erythroid_challenge.py" --output "$FIG4_CORRECTION_OUTPUT" --device cpu
fi
"$FIG4_CORRECTION_PYTHON" -u "$FIG4_CORRECTION_ROOT/blood_menet/scripts/35_report_reference_correction.py" --output "$FIG4_CORRECTION_OUTPUT"
