#!/usr/bin/env bash
set -Eeuo pipefail
fig=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$fig/.."
py="$PWD/Fig4/env/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$fig"/{source_data,work,provenance,legends}
exec 9>"$fig/work/publish.lock"
flock 9
case "$#" in
  0) mode=render ;;
  1) mode="$1" ;;
  *) mode=unknown ;;
esac
case "$mode" in
  --recompute)
    # Reuse an alignment index only if the input and decoder signatures agree.
    for script in prepare_depth link_blood blast_sites eb50_depth modification_benchmark native_depth specimen_test; do
      "$py" "$fig/scripts/$script.py"
    done ;&
  --regulatory)
    for script in tf_scan tf_common tf_features tf_snvs tf_variants tf_substitutions tf_statistics tf_panel tf_cohorts tf_zeb tf_promoters tf_audit tf_linked tf_alleles tf_focus tf_diagnosis tf_permutation cancer_sites subtype_summary; do
      "$py" "$fig/scripts/$script.py"
    done ;;
  --check) exec "$py" "$fig/scripts/validate.py" ;;
  render) ;;
  *) echo "Usage: bash Fig5/make_figure5.sh [--recompute|--regulatory|--check]" >&2; exit 2 ;;
esac
"$py" "$fig/scripts/regulatory_plots.py"
bash run_settings/paper_figures/export.sh Fig5
"$py" "$fig/scripts/validate.py"
