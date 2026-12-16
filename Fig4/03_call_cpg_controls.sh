#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
FIG4_CONTROLS="$FIG4_ROOT/cpg_calling/raw_data/public_validation"
FIG4_ROCK_PYTHON="$FIG4_ROOT/cpg_calling/tools/rockfish/env/bin/python"
"$FIG4_ROCK_PYTHON" "$FIG4_CONTROLS/gather_controls.py" --verify-only
"$FIG4_ROCK_PYTHON" "$FIG4_ROOT/cpg_calling/scripts/launch_cpg_calling.py" controls --batchsize 64
for FIG4_CONTROL in Ecoli_DM_5kHz Ecoli_DM_MSssI_5kHz; do
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/run_requant_control.py" --control "$FIG4_CONTROLS/$FIG4_CONTROL" --reference "$FIG4_CONTROLS/ecoli.fa" --threads 8
done
"$FIG4_ROCK_PYTHON" "$FIG4_CONTROLS/assess_controls.py"
