#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
FIG4_DOWNLOAD_PYTHON=${FIG4_DOWNLOAD_PYTHON:-"$FIG4_ROOT/env/bin/python"}
if [[ ! -x "$FIG4_DOWNLOAD_PYTHON" ]]; then FIG4_DOWNLOAD_PYTHON=python3; fi
exec "$FIG4_DOWNLOAD_PYTHON" "$FIG4_ROOT/scripts/methylome_download_manager.py" "$@"
