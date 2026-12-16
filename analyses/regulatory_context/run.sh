#!/usr/bin/env bash
# Rebuild the extra panels after preparing Supplementary Figure 7 and both companion analyses.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/Fig5/scripts:$PWD/analyses/external_methylomes/scripts"
py="$PWD/Fig4/env/bin/python"
here="$PWD/analyses/regulatory_context"
public="$PWD/analyses/external_methylomes"
clinical="$PWD/analyses/clinical_associations"
(cd "$here/inputs" && sha256sum --check --quiet SHA256SUMS)

if [[ ${1:-} == --check ]]; then
    exec "$py" "$here/scripts/validate.py"
fi
if (( $# )); then
    echo "Usage: bash analyses/regulatory_context/run.sh [--check]" >&2
    exit 2
fi
mkdir -p "$here/results"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export EXTERNAL_BUILD_DIR="$scratch/public"
export CLINICAL_RESULTS_DIR="$scratch/clinical"
for stage in coordinates decode; do
    "$py" "$public/scripts/$stage.py"
done
cmp "$EXTERNAL_BUILD_DIR/results/mapping.tsv" "$public/results/mapping.tsv"
"$py" "$clinical/scripts/loci.py"
cmp "$CLINICAL_RESULTS_DIR/locus_coverage.tsv" "$clinical/results/locus_coverage.tsv"
"$py" "$public/scripts/motifs.py" --prepare
"$py" "$public/scripts/motifs.py"
cmp "$EXTERNAL_BUILD_DIR/results/motifs.tsv" "$public/results/motifs.tsv"

for stage in go profiles ctcf sensitivity clinical diagnoses validate; do
    "$py" "$here/scripts/$stage.py"
done
