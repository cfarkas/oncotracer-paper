#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/summarize_methylome_benchmark.py" "$@"

if [[ -f "$FIG4_ROOT/single_cell/inputs/atlas_manifest.json" ]]; then
  "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/report_single_cell_references.py"
fi
