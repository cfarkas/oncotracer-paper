#!/usr/bin/env bash
set -Eeuo pipefail
SUPP2_BUILD_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUPP2_RENDER_ONLY=0
printf -v SUPP2_BUILD_COMMAND '%q ' bash "$SUPP2_BUILD_ROOT/make_supp2.sh" "$@"
export SUPP2_BUILD_COMMAND
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
 printf '%s\n' 'Usage: bash make_supp2.sh [--render-only]' 'Default: 00_env through 06_validate. Frozen source: completed prior analyses used by Fig2.' 'Render only: 00_env, 05_make_supp2 and 06_validate. Inputs and results are preserved.'
 exit 0
fi
if [[ ${1:-} == --render-only ]]; then SUPP2_RENDER_ONLY=1; shift; fi
if (($#)); then printf 'Unknown argument: %s\n' "$1" >&2; exit 2; fi
mkdir -p "$SUPP2_BUILD_ROOT/logs"
exec 9>"$SUPP2_BUILD_ROOT/.make_supp2.lock"
flock -n 9 || { printf '%s\n' 'A Supplementary Figure 2 build is already active.' >&2; exit 1; }
for SUPP2_STEP in "$SUPP2_BUILD_ROOT"/[0-9][0-9]_*.sh; do
 SUPP2_NAME=$(basename -- "$SUPP2_STEP")
 if [[ $SUPP2_RENDER_ONLY == 1 && $SUPP2_NAME != 00_* && $SUPP2_NAME != 05_* && $SUPP2_NAME != 06_* ]]; then continue; fi
 printf 'Running %s\n' "$SUPP2_NAME"
 bash "$SUPP2_STEP" 2>&1 | tee "$SUPP2_BUILD_ROOT/logs/${SUPP2_NAME%.sh}.log"
done
printf 'Complete: %s\n' "$SUPP2_BUILD_ROOT/Supplementary_Figure_2.pdf"
