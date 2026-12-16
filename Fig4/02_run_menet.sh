#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for FIG4_SCRIPT in 00_environment.py inspect_model.py 01_extract.py 02_features.py 03_predict.py 04_summarize.py; do
  "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/../Supp3/scripts/$FIG4_SCRIPT"
done
