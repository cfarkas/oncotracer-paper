#!/usr/bin/env bash
# Entry point: numbered steps, dependency-aware execution, no new terminal windows.
set -Eeuo pipefail
# Current builds use the canonical entry point; benchmark modes remain below.
if [[ "${1:---draft}" == --draft || "${1:-}" == --resume || "${1:-}" == --verify-only ]]; then
  exec bash "$(dirname -- "${BASH_SOURCE[0]}")/reproduce_fig1.sh" "${1:---resume}"
fi
PAPER_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PAPER_ROOT
source "$PAPER_ROOT/scripts/lib/common.sh"
mode=${1:---draft}
case "$mode" in
  -h|--help)
    cat <<'EOF'
Usage: bash reproduce_figure1.sh [--draft|--full|--start-analyses|--status]
  --draft           Build the current English figure from completed CNA stages.
  --full            Wait for verified stable 3.0 and all raw-read benchmarks;
                    run methylation, then prepare and validate final figures.
  --start-analyses   Start/resume the Figure 1 methylation service.
  --status          Show the benchmark gate and independent analysis states.
Individual numbered scripts are in scripts/. Existing pipeline outputs are not renamed.
EOF
    exit 0 ;;
  --status)
    bash "$SCRIPT_DIR/01_run_oncotracer.sh" --status
    systemctl --user show oncotracer-paper-methylation-20261109.service --property=Id,ActiveState,SubState,Result,MainPID
    exit 0 ;;
  --start-analyses)
    exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/start_concurrent_analyses.py" ;;
  --draft|--full) ;;
  *) echo "Unknown mode: $mode; use --help" >&2;exit 2 ;;
esac
exec 9>"$PAPER_ROOT/analyses/Fig1/.reproduce.lock"
flock -n 9 || { echo 'Another figure build is running.' >&2;exit 1; }
bash "$SCRIPT_DIR/00_install_oncotracer_third_parties.sh" --check
if [[ "$mode" == --full ]]; then
  bash "$SCRIPT_DIR/01_run_oncotracer.sh" --wait
  bash "$SCRIPT_DIR/02_marlin_sturgeon.sh" --all --threads 4
  study_source=benchmark
else
  bash "$SCRIPT_DIR/01_run_oncotracer.sh" --status
  if [[ ! -f "$PAPER_ROOT/analyses/Fig1/methylation/run_plan.json" ]]; then
    bash "$SCRIPT_DIR/02_marlin_sturgeon.sh" --plan --threads 4
  fi
  study_source=current
fi
bash "$SCRIPT_DIR/04_prepare_metadata.sh" --source "$study_source"
if [[ "$mode" == --draft && -f "$PAPER_ROOT/analyses/Fig1/cns_corrected/run_plan.json" ]]; then
  "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/use_corrected_cns.py"
fi
bash "$SCRIPT_DIR/05_prepare_genome_profiles.sh" --source "$study_source"
if [[ "$mode" == --draft && -f "$PAPER_ROOT/analyses/Fig1/ichorcna_fallback/run_summary.json" ]]; then
  bash "$SCRIPT_DIR/05a_try_ichorcna.sh" --reuse-only
fi
if [[ "$mode" == --draft && -f "$PAPER_ROOT/analyses/Fig1/marlin_correction_20261110/run_plan.json" ]]; then
  "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/run_marlin_correction.py" --reuse-only
fi
if [[ "$mode" == --draft && -f "$PAPER_ROOT/analyses/Fig1/ichorcna_ffpe/summary.tsv" ]]; then
  bash "$SCRIPT_DIR/05b_try_ffpe_ichorcna.sh" --reuse-only
fi
bash "$SCRIPT_DIR/06_analyze_methylation.sh" --source "$study_source"
if [[ "$mode" == --full ]]; then
  bash "$SCRIPT_DIR/07_make_figure1.sh" --final
  bash "$SCRIPT_DIR/08_make_resource_figure.sh"
  bash "$SCRIPT_DIR/09_validate_figure1.sh" --require-final
else
  bash "$SCRIPT_DIR/07_make_figure1.sh"
  "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/cns_revision_report.py"
  bash "$SCRIPT_DIR/08_make_resource_figure.sh" --preview
  bash "$SCRIPT_DIR/09_validate_figure1.sh"
fi
printf 'Figure build complete: %s\n' "$PAPER_ROOT/Fig1/Figure_1.pdf"
