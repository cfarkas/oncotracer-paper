#!/usr/bin/env bash
set -Eeuo pipefail
# Current publication: selected calls and automatically chosen blood and CNS projections.
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FIG4_MODE=${1:---full}
case "$FIG4_MODE" in
 --help|-h)
  printf '%s\n' 'Usage: bash Fig4/make_figure4.sh [--full|--render-only|--download-only|--verify-downloads|--collect-blood|--blood-model|--callers-only|--recall-selected|--reference-only|--constrained-benchmark|--plan]' 'Full validates the completed scientific inputs, exports the figures, and runs all publication checks.' 'Collection is separate: new public datasets require assembly, donor and label audits before training.'; exit 0 ;;
 --full|--render-only|--download-only|--verify-downloads|--collect-blood|--blood-model|--callers-only|--recall-selected|--reference-only|--constrained-benchmark|--plan) ;;
 *) printf 'Unknown or retired option: %s\n' "$FIG4_MODE" >&2; exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "$FIG4_MODE" == --constrained-benchmark ]]; then
  shift
  if [[ "${1:-}" == --blood-blends ]]; then
    shift
    exec "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/constrained_benchmark/blood_parafac_blends.py" "$@"
  fi
  exec "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/constrained_benchmark/benchmark.py" "$@"
fi
mkdir -p "$FIG4_ROOT/logs" "$FIG4_ROOT/provenance"
stage() { local FIG4_STEP="$1"; shift; printf 'Running %s\n' "$FIG4_STEP"; bash "$FIG4_ROOT/$FIG4_STEP" "$@" 2>&1 | tee "$FIG4_ROOT/logs/${FIG4_STEP%.sh}.log"; }
if [[ "$FIG4_MODE" == --plan ]]; then
 printf '%s\n' '01 collect and audit public inputs; 03 donor-separated blood-model pilot; 04 model checks; 05 calling and matched-reference comparisons; 06 publication figures; 07 full validation.' 'Blood consensus and constrained CNS fits are benchmarked separately and routed by registry domain.'
 "${FIG4_BASE_PYTHON:-python3}" "$FIG4_ROOT/scripts/gather_all_methylome_data.py" --plan
 exit 0
fi
if [[ "$FIG4_MODE" == --collect-blood ]]; then stage 01_gather_blood_methylomes.sh --archive-7z --clean-failed; exit 0; fi
exec 9>"$FIG4_ROOT/.make_figure4.lock"
flock -n 9 || { printf '%s\n' 'Another Figure 4 build is active.' >&2; exit 1; }
stage 00_env.sh
case "$FIG4_MODE" in
 --download-only) "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/00_require_inputs.py"; stage 01_gather_all_methylome_data.sh bootstrap; stage 01_gather_cpg_calling_data.sh; exit 0 ;;
 --verify-downloads) stage 01_gather_all_methylome_data.sh --offline; stage 01_gather_cpg_calling_data.sh --verify-only; exit 0 ;;
 --blood-model) stage 03_train_blood_menet.sh; exit 0 ;;
 --recall-selected) stage 05_recall_selected_libraries.sh; exit 0 ;;
 --reference-only) stage 05_compare_reference_refinement.sh --offline; exit 0 ;;
 --callers-only)
  stage 01_gather_cpg_calling_data.sh
  stage 02_prepare_cpg_pilot.sh
  stage 03_call_cpg_pilot.sh
  stage 03_call_cpg_controls.sh
  stage 03_test_additional_dorado.sh
  stage 04_compare_cpg_callers.sh
  stage 05_replay_methylation_classifiers.sh
  exit 0 ;;
esac
# Completed source manifests are verified by publication_sources, never regenerated
# from newly downloaded references during a publication render.
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/validate_reference_results.py"
stage 04_validate_blood_menet.sh
stage 06_make_figure4.sh
stage 07_validate_figure4.sh
printf 'Complete: %s\n' "$FIG4_ROOT/Figure_4.pdf" "$FIG4_ROOT/../Supp3/Supplementary_Figure_3.pdf"
