#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_INCREMENTAL_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "${FIG4_BASE_PYTHON:-$FIG4_INCREMENTAL_ROOT/env/bin/python}" -u   "$FIG4_INCREMENTAL_ROOT/scripts/training_console.py" "$@"
