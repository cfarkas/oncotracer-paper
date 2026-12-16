#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
FIG3_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FIG3_PYTHON="${FIG3_PYTHON:-/usr/bin/python3}"
FIG3_SLIDE_PYTHON="${FIG3_SLIDE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python}"
export FIG3_SLIDE_PYTHON
mode="${1:---all}"
if (( $# > 1 )); then echo 'Usage: make_figure3.sh [--all|--render-only|--verify-only]' >&2; exit 2; fi
run_step() {
  local interpreter="$1" step="$2"
  echo "Figure 3: ${step}"
  "$interpreter" "$FIG3_DIR/scripts/$step.py" > "$FIG3_DIR/logs/$step.log" 2>&1 || { cat "$FIG3_DIR/logs/$step.log" >&2; return 1; }
  tail -n 1 "$FIG3_DIR/logs/$step.log"
}
case "$mode" in
  --verify-only) run_step "$FIG3_PYTHON" validate ;;
  --render-only)
    run_step "$FIG3_PYTHON" workbook
    run_step "$FIG3_PYTHON" render
    run_step "$FIG3_PYTHON" validate ;;
  --all)
    run_step "$FIG3_PYTHON" prepare
    run_step "$FIG3_SLIDE_PYTHON" histology
    run_step "$FIG3_PYTHON" annotate
    run_step "$FIG3_PYTHON" review
    run_step "$FIG3_PYTHON" workbook
    run_step "$FIG3_PYTHON" render
    run_step "$FIG3_PYTHON" validate ;;
  *) echo 'Usage: make_figure3.sh [--all|--render-only|--verify-only]' >&2; exit 2 ;;
esac
bash "$(dirname -- "$0")/../run_settings/paper_figures/export.sh" Fig3
