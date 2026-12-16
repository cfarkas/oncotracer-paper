#!/usr/bin/env bash
set -Eeuo pipefail
FIG1_BUILD_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PAPER_ROOT=$(cd -- "$FIG1_BUILD_ROOT/.." && pwd)
export PYTHONDONTWRITEBYTECODE=1
source "$FIG1_BUILD_ROOT/scripts/lib/common.sh"
FIG1_BUILD_MODE=${1:---verify-only}
case "$FIG1_BUILD_MODE" in
 --help|-h)
   printf '%s\n' 'Usage: bash make_figure1.sh [--verify-only|--resume|--oncotracer --verify-only|--status|--full]' 'Default: run 00 through 07 using checksum-verified completed analyses.' '--resume: also run a missing correction stage.' '--oncotracer --verify-only: verify native OncoTracer parity in analyses/Fig1; no second Fig1 export.'
   exit 0 ;;
 --oncotracer) shift; exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/reproduce_with_oncotracer.py" "$@" ;;
 --full|--status|--start-analyses) exec bash "$PAPER_ROOT/reproduce_figure1.sh" "$@" ;;
 --verify-only|--resume) ;;
 --draft) FIG1_BUILD_MODE=--verify-only ;;
 *) printf 'Unknown option: %s\n' "$FIG1_BUILD_MODE" >&2; exit 2 ;;
esac
cd -- "$PAPER_ROOT"
mkdir -p analyses/Fig1 "$FIG1_BUILD_ROOT/logs"
exec 9>analyses/Fig1/.reproduce.lock
flock -n 9 || { printf '%s\n' 'Another Figure 1 build is active.' >&2; exit 1; }
for FIG1_STEP in "$FIG1_BUILD_ROOT"/[0-9][0-9]_*.sh; do
  printf 'Running %s\n' "$(basename -- "$FIG1_STEP")"
  bash "$FIG1_STEP" "$FIG1_BUILD_MODE" 2>&1 | tee "$FIG1_BUILD_ROOT/logs/$(basename -- "${FIG1_STEP%.sh}").log"
done
printf 'Complete: %s\n' "$FIG1_BUILD_ROOT/Figure_1.pdf"
