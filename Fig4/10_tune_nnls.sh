#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
exec 9>"$FIG4_ROOT/blood_menet/.nnls_refit.lock"
flock -n 9 || { printf '%s\n' 'An NNLS tuning job is already running.' >&2; exit 1; }
"$FIG4_ROOT/env/bin/python" -m unittest discover -s "$FIG4_ROOT/tests" -p test_nnls_refit.py
"$FIG4_ROOT/env/bin/python" -u "$FIG4_ROOT/blood_menet/scripts/22_tune_nnls.py" "$@"
NNLS_OUTPUT="$FIG4_ROOT/blood_menet/nnls_refit_20261123"
NNLS_EXPECT_OUTPUT=0
for NNLS_ARG in "$@"; do
  if [[ "$NNLS_EXPECT_OUTPUT" == 1 ]]; then NNLS_OUTPUT="$NNLS_ARG"; NNLS_EXPECT_OUTPUT=0
  elif [[ "$NNLS_ARG" == --output ]]; then NNLS_EXPECT_OUTPUT=1
  elif [[ "$NNLS_ARG" == --output=* ]]; then NNLS_OUTPUT="${NNLS_ARG#--output=}"
  fi
done
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/23_validate_nnls_refit.py" --output "$NNLS_OUTPUT"
