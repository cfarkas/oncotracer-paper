#!/usr/bin/env bash
set -Eeuo pipefail
FIG2_BUILD_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FIG2_RENDER_ONLY=0
printf -v FIG2_BUILD_COMMAND '%q ' bash "$FIG2_BUILD_ROOT/make_figure2.sh" "$@"
export FIG2_BUILD_COMMAND
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
 printf '%s\n' 'Usage: bash make_figure2.sh [--source-root COMPLETED_OUTPUT_ROOT] [--render-only]' 'Default source: ../oncotracer_outputs. An unfinished source is rejected.' 'All steps 00_env through 07_validate run by default. Cached audits are identity checked.'
 exit 0
fi
if [[ ${1:-} == --render-only ]]; then FIG2_RENDER_ONLY=1; shift; fi
mkdir -p "$FIG2_BUILD_ROOT/logs"
exec 9>"$FIG2_BUILD_ROOT/.make_figure2.lock"
flock -n 9 || { printf '%s\n' 'A Figure 2 build is already active.' >&2; exit 1; }
for FIG2_STEP in "$FIG2_BUILD_ROOT"/[0-9][0-9]_*.sh; do
 FIG2_NAME=$(basename -- "$FIG2_STEP")
 if [[ $FIG2_RENDER_ONLY == 1 && $FIG2_NAME != 00_* && $FIG2_NAME != 06_* && $FIG2_NAME != 07_* ]]; then continue; fi
 printf 'Running %s\n' "$FIG2_NAME"
 if [[ $FIG2_NAME == 01_* ]]; then
  bash "$FIG2_STEP" "$@" 2>&1 | tee "$FIG2_BUILD_ROOT/logs/${FIG2_NAME%.sh}.log"
 else
  bash "$FIG2_STEP" 2>&1 | tee "$FIG2_BUILD_ROOT/logs/${FIG2_NAME%.sh}.log"
 fi
done
printf 'Complete: %s\n' "$FIG2_BUILD_ROOT/Figure_2.pdf"
