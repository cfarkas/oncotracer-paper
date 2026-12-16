#!/usr/bin/env bash
set -Eeuo pipefail
SUPP1_BUILD_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUPP1_REUSE=0
case "${1:-}" in
 --help|-h) printf '%s\n' 'Usage: bash make_supp1.sh [--plot-only] [--source DIR --annotation FILE]' 'Default: run 00 environment, 01 read extraction, 02 rendering, 03 validation.'; exit 0 ;;
 --plot-only) SUPP1_REUSE=1; shift ;;
esac
mkdir -p "$SUPP1_BUILD_ROOT/logs"
exec 9>"$SUPP1_BUILD_ROOT/.make_supp1.lock"
flock -n 9 || { printf '%s\n' 'Another Supplementary Figure 1 build is active.' >&2; exit 1; }
for SUPP1_STEP in "$SUPP1_BUILD_ROOT"/[0-9][0-9]_*.sh; do
 SUPP1_STEP_NAME=$(basename -- "$SUPP1_STEP")
 if [[ "$SUPP1_STEP_NAME" == 01_* && "$SUPP1_REUSE" == 1 ]]; then continue; fi
 printf 'Running %s\n' "$SUPP1_STEP_NAME"
 if [[ "$SUPP1_STEP_NAME" == 01_* ]]; then
  bash "$SUPP1_STEP" "$@" 2>&1 | tee "$SUPP1_BUILD_ROOT/logs/${SUPP1_STEP_NAME%.sh}.log"
 else
  bash "$SUPP1_STEP" 2>&1 | tee "$SUPP1_BUILD_ROOT/logs/${SUPP1_STEP_NAME%.sh}.log"
 fi
done
