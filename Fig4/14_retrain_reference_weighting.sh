#!/usr/bin/env bash
# Two concurrent GPU workers, four CPU threads each; previous models remain frozen.
set -Eeuo pipefail
FIG4_TRAIN_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FIG4_TRAIN_PYTHON="${FIG4_BASE_PYTHON:-$FIG4_TRAIN_ROOT/env/bin/python}"
FIG4_TRAIN_OUTPUT="${1:-$FIG4_TRAIN_ROOT/blood_menet/retrained_20261125}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$FIG4_TRAIN_OUTPUT/logs"
"$FIG4_TRAIN_PYTHON" -m unittest discover -s "$FIG4_TRAIN_ROOT/tests" -p test_reference_weighting.py
"$FIG4_TRAIN_PYTHON" -u "$FIG4_TRAIN_ROOT/blood_menet/scripts/39_prepare_adult_erythroid.py" --output "$FIG4_TRAIN_OUTPUT"
"$FIG4_TRAIN_PYTHON" -u "$FIG4_TRAIN_ROOT/blood_menet/scripts/40_retrain_reference_weighting.py" --output "$FIG4_TRAIN_OUTPUT" --task broad > "$FIG4_TRAIN_OUTPUT/logs/broad_training.log" 2>&1 &
FIG4_BROAD_PID=$!
"$FIG4_TRAIN_PYTHON" -u "$FIG4_TRAIN_ROOT/blood_menet/scripts/40_retrain_reference_weighting.py" --output "$FIG4_TRAIN_OUTPUT" --task fine > "$FIG4_TRAIN_OUTPUT/logs/fine_training.log" 2>&1 &
FIG4_FINE_PID=$!
FIG4_BROAD_STATUS=0
FIG4_FINE_STATUS=0
wait "$FIG4_BROAD_PID" || FIG4_BROAD_STATUS=$?
wait "$FIG4_FINE_PID" || FIG4_FINE_STATUS=$?
if (( FIG4_BROAD_STATUS || FIG4_FINE_STATUS )); then
  printf 'Training failed: broad=%s fine=%s; inspect the separate logs.\n' "$FIG4_BROAD_STATUS" "$FIG4_FINE_STATUS" >&2
  exit 1
fi
"$FIG4_TRAIN_PYTHON" "$FIG4_TRAIN_ROOT/blood_menet/scripts/41_report_reference_weighting.py" --output "$FIG4_TRAIN_OUTPUT"
"$FIG4_TRAIN_PYTHON" "$FIG4_TRAIN_ROOT/blood_menet/scripts/42_repeat_external_weighting_checks.py" --output "$FIG4_TRAIN_OUTPUT"
