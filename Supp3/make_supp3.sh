#!/usr/bin/env bash
set -Eeuo pipefail
# Supplementary Figures 3 and 4. Model comparisons, detection metrics and mixture error.
SUPP3_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FIG4_ROOT=$(cd -- "$SUPP3_ROOT/../Fig4" && pwd)
SUPP3_MODE=${1:---full}
case "$SUPP3_MODE" in
 --help|-h)
  printf '%s\n' 'Usage: bash Supp3/make_supp3.sh [--full|--render-only|--supplement-only|--validate-only]' \
   '--full / --render-only   dependency-ordered Figure 4 workflow (Figure 4 renders first, then both supplements)' \
   '--supplement-only        refresh cohort scores and render the two single-page supplements and sync Figure 4 if shared inputs changed' \
   '--validate-only          the complete Figure 4 + supplement validation chain' \
   'See Supp3/README.txt for the original blood benchmark and the additional donor-held-out fits.'
  exit 0 ;;
 --full|--render-only) exec bash "$FIG4_ROOT/make_figure4.sh" "$SUPP3_MODE" ;;
 --supplement-only)
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
  mkdir -p "$SUPP3_ROOT/logs"
  exec 9>"$FIG4_ROOT/.make_figure4.lock"
  flock -n 9 || { printf '%s\n' 'A Figure 4 build is active.' >&2; exit 1; }
  "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cns_fine/analyze.py"
  "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/read_attention/calibrate_blood.py"
  "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/read_attention/score.py"
  if ! "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/cohort_publication.py" --figure-current; then
    printf '%s\n' 'Shared estimates or the Figure 4 renderer changed. Rebuilding both figures.'
    flock -u 9
    exec bash "$FIG4_ROOT/make_figure4.sh" --render-only
  fi
  "$FIG4_ROOT/env/bin/python" "$SUPP3_ROOT/scripts/06_render.py" 2>&1 | tee "$SUPP3_ROOT/logs/06_render.log"
  "$FIG4_ROOT/env/bin/python" "$SUPP3_ROOT/scripts/07_validate.py" 2>&1 | tee "$SUPP3_ROOT/logs/07_validate.log"
  "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/08_record_paper_update.py"
  printf 'Complete: %s\n' "$SUPP3_ROOT/Supplementary_Figure_3.pdf" "$SUPP3_ROOT/../Supp4/Supplementary_Figure_4.pdf" ;;
 --validate-only)
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
  exec bash "$FIG4_ROOT/07_validate_figure4.sh" ;;
 *) printf 'Unknown option: %s\n' "$SUPP3_MODE" >&2; exit 2 ;;
esac
