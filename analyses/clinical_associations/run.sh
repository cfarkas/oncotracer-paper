#!/usr/bin/env bash
# Rebuild the observation matrix and check every result against a fresh analysis.
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
root=$PWD/analyses/clinical_associations
public=$PWD/analyses/external_methylomes
py=$PWD/Fig4/env/bin/python
slide=${FIG3_SLIDE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python}
mode=${1:---compare}
case "$mode" in
    --compare|--publish) ;;
    *) echo 'Usage: bash analyses/clinical_associations/run.sh [--compare|--publish]' >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
scratch=$(mktemp -d "${TMPDIR:-/tmp}/oncotracer-clinical.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export EXTERNAL_BUILD_DIR="$scratch/public"
export CLINICAL_RESULTS_DIR="$scratch/clinical"
mkdir -p "$CLINICAL_RESULTS_DIR"
echo 'Extracting independent patient-level summaries'
"$slide" "$root/scripts/histology_features.py"
for stage in coordinates decode; do
    echo "$stage"
    "$py" "$public/scripts/$stage.py"
done
"$py" "$public/scripts/motifs.py" --prepare
"$py" "$public/scripts/motifs.py"
for key in mapping motifs; do
    cmp "$public/results/$key.tsv" "$EXTERNAL_BUILD_DIR/results/$key.tsv"
done
for stage in phenotypes loci tests disjoint transfer highlights check_groups local_regions publish; do
    echo "$stage"
    "$py" "$root/scripts/$stage.py"
done
if [[ "$mode" == "--publish" ]]; then
    mkdir -p "$root/results"
    cp "$CLINICAL_RESULTS_DIR"/* "$root/results/"
else
    diff -qr "$root/results" "$CLINICAL_RESULTS_DIR"
    echo "All clinical results reproduced exactly."
fi
