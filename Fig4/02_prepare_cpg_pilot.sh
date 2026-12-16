#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$FIG4_ROOT/cpg_calling/tools/pod5_env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/02_prepare_matched_pilot.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/02_prepare_pilot_reference.py"
