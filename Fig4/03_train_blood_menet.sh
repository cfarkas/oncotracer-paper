#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/00_require_inputs.py" --cache-references
# Frozen donor-separated pilot. Newly collected studies require a new audited experiment.
if [[ ! -f "$FIG4_ROOT/blood_menet/provenance/preparation.json" ]]; then
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/01_prepare.py"
fi
if [[ ! -f "$FIG4_ROOT/blood_menet/coarse8/provenance/preparation.json" ]]; then
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/03_prepare_coarse.py"
fi
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/02_train.py" "$@"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/02_train.py" --experiment coarse8 "$@"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/04_validate.py"
