#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_MENET_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec nice -n 15 ionice -c 3 "${FIG4_BASE_PYTHON:-$FIG4_MENET_ROOT/env/bin/python}" -u \
  "$FIG4_MENET_ROOT/blood_menet/scripts/menet_download_training.py" "$@"
