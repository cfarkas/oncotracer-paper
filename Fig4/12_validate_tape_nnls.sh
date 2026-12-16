#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_HOLDOUT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FIG4_HOLDOUT_OUTPUT="$FIG4_HOLDOUT_ROOT/blood_menet/hybrid_20261124"
FIG4_HOLDOUT_DEVICE=cuda:0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) FIG4_HOLDOUT_OUTPUT="$2"; shift 2;;
    --device) FIG4_HOLDOUT_DEVICE="$2"; shift 2;;
    *) echo "Usage: $0 [--output /path/to/completed/experiment] [--device cuda:0]" >&2; exit 2;;
  esac
done
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
FIG4_HOLDOUT_PYTHON="${FIG4_BASE_PYTHON:-$FIG4_HOLDOUT_ROOT/env/bin/python}"
[[ -f "$FIG4_HOLDOUT_OUTPUT/completed.json" ]] || { echo 'Run 11_compare_tape_nnls.sh to completion first.' >&2; exit 1; }
"$FIG4_HOLDOUT_PYTHON" "$FIG4_HOLDOUT_ROOT/blood_menet/scripts/26_validate_hybrid_comparison.py" --output "$FIG4_HOLDOUT_OUTPUT"
if [[ ! -f "$FIG4_HOLDOUT_OUTPUT/provenance/additional_report.json" ]]; then
  "$FIG4_HOLDOUT_PYTHON" "$FIG4_HOLDOUT_ROOT/blood_menet/scripts/27_report_hybrid_external.py" --output "$FIG4_HOLDOUT_OUTPUT"
fi
FIG4_HOLDOUT_PREPARED="$FIG4_HOLDOUT_ROOT/blood_menet/hybrid_20261124/new_normal_holdout"
if [[ ! -f "$FIG4_HOLDOUT_PREPARED/prepared.json" ]]; then
  "$FIG4_HOLDOUT_PYTHON" "$FIG4_HOLDOUT_ROOT/blood_menet/scripts/28_prepare_new_normal_holdout.py"
fi
"$FIG4_HOLDOUT_PYTHON" - "$FIG4_HOLDOUT_PREPARED" "$FIG4_HOLDOUT_OUTPUT" <<'PY'
from pathlib import Path
import sys
source=Path(sys.argv[1]).resolve();target=Path(sys.argv[2]).resolve()/'new_normal_holdout'
target.mkdir(parents=True,exist_ok=True)
if source!=target:
    for name in ['prepared.json','references.npz','samples.tsv']:
        destination=target/name
        if not destination.exists():destination.symlink_to(source/name)
        elif destination.resolve()!=(source/name).resolve():raise ValueError('Conflicting prepared holdout file: '+str(destination))
PY
if [[ ! -f "$FIG4_HOLDOUT_OUTPUT/new_normal_holdout/assessment.json" ]]; then
  "$FIG4_HOLDOUT_PYTHON" -u "$FIG4_HOLDOUT_ROOT/blood_menet/scripts/29_assess_new_normal_holdout.py" --output "$FIG4_HOLDOUT_OUTPUT" --device "$FIG4_HOLDOUT_DEVICE"
fi
"$FIG4_HOLDOUT_PYTHON" "$FIG4_HOLDOUT_ROOT/blood_menet/scripts/30_validate_new_normal_holdout.py" --output "$FIG4_HOLDOUT_OUTPUT"
"$FIG4_HOLDOUT_PYTHON" "$FIG4_HOLDOUT_ROOT/blood_menet/scripts/32_package_hybrid_comparison.py" --output "$FIG4_HOLDOUT_OUTPUT"
