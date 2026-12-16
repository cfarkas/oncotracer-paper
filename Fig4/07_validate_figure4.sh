#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/constrained_benchmark/benchmark.py" --verify
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/04_validate.py"
if [[ "${1:-}" != --science-only ]]; then
 bash "$FIG4_ROOT/../Fig1/07_validate_figure1.sh"
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/validate_reference_results.py"
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/07_validate_cpg_callers.py"
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/../Supp3/scripts/07_validate.py"
fi
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/07_validate.py" "$@"
if [[ "${1:-}" != --science-only ]]; then
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/validate_methylome_benchmark.py"
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/validate_single_cell_methylomes.py"
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/review_reference_results.py"
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/08_record_paper_update.py"
fi
