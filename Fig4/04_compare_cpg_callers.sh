#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mapfile -t FIG4_SAMPLES < <("$FIG4_ROOT/env/bin/python" -c 'import csv,sys; print("\n".join(r["sample"] for r in csv.DictReader(open(sys.argv[1]),delimiter="\t")))' "$FIG4_ROOT/cpg_calling/source_data/pilot_manifest.tsv")
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/04_batch_dorado_export.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/04_export_f5c.py" --samples "${FIG4_SAMPLES[@]}"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/05_compare_callers.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/05_compare_callers.py" --include-v4r1
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/07_validate_cpg_callers.py"
