#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_HYBRID_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
FIG4_HYBRID_PYTHON="${FIG4_BASE_PYTHON:-$FIG4_HYBRID_ROOT/env/bin/python}"
"$FIG4_HYBRID_PYTHON" "$FIG4_HYBRID_ROOT/blood_menet/scripts/25_prepare_hybrid_dependencies.py"
"$FIG4_HYBRID_PYTHON" -m unittest discover -s "$FIG4_HYBRID_ROOT/tests" -p test_hybrid_methylation.py
"$FIG4_HYBRID_PYTHON" -u "$FIG4_HYBRID_ROOT/blood_menet/scripts/24_compare_tape_nnls.py" "$@"
FIG4_HYBRID_OUTPUT="$FIG4_HYBRID_ROOT/blood_menet/hybrid_20261124"
FIG4_HYBRID_EXPECT_OUTPUT=0
for FIG4_HYBRID_ARG in "$@"; do
  if [[ "$FIG4_HYBRID_EXPECT_OUTPUT" == 1 ]]; then FIG4_HYBRID_OUTPUT="$FIG4_HYBRID_ARG"; FIG4_HYBRID_EXPECT_OUTPUT=0
  elif [[ "$FIG4_HYBRID_ARG" == --output ]]; then FIG4_HYBRID_EXPECT_OUTPUT=1
  elif [[ "$FIG4_HYBRID_ARG" == --output=* ]]; then FIG4_HYBRID_OUTPUT="${FIG4_HYBRID_ARG#--output=}"
  fi
done
"$FIG4_HYBRID_PYTHON" "$FIG4_HYBRID_ROOT/blood_menet/scripts/26_validate_hybrid_comparison.py" --output "$FIG4_HYBRID_OUTPUT"
