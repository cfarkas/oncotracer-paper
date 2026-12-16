#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/05_prepare_depths.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/05_summarize.py" "$@"
