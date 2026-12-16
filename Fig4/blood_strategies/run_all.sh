#!/usr/bin/env bash
# Complete blood/marrow strategy benchmark (Supplementary Figure 3; Figure 4C adoption rule).
# Usage: bash Fig4/blood_strategies/run_all.sh [OUTPUT_DIR]   (run from Paper; resumable, cached per stage)
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:-$ROOT/run_20261128}
PY="$ROOT/../env/bin/python"
RUN="$ROOT/scripts/run_benchmark.py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
mkdir -p "$OUT/logs"
PARTS=(outer_fold1 outer_fold2 outer_fold3 final)
parallel_stage() {  # CPU stages: one process per partition, 24 workers each
  local stage=$1 pids=() p
  for p in "${PARTS[@]}"; do
    nice -n 5 "$PY" "$RUN" --output "$OUT" --stage "$stage" --partitions "$p" --workers 24 > "$OUT/logs/${stage}_${p}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}
echo "[run_all] tune $(date -Is)";     parallel_stage tune
echo "[run_all] hybrid $(date -Is)";   parallel_stage hybrid
for p in "${PARTS[@]}"; do             # GPU stage: one partition at a time
  echo "[run_all] neural $p $(date -Is)"
  nice -n 5 "$PY" "$RUN" --output "$OUT" --stage neural --partitions "$p" --device cuda:0 --workers 32 > "$OUT/logs/neural_${p}.log" 2>&1
done
echo "[run_all] rule $(date -Is)";     "$PY" "$RUN" --output "$OUT" --stage rule > "$OUT/logs/rule.log" 2>&1
echo "[run_all] evaluate $(date -Is)"; parallel_stage evaluate
echo "[run_all] report $(date -Is)";   "$PY" "$ROOT/scripts/report.py" --output "$OUT" > "$OUT/logs/report.log" 2>&1
echo "[run_all] complete $(date -Is)"
