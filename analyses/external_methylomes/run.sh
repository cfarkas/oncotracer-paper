#!/usr/bin/env bash
# Reproduce Tables 27–29 in an isolated build tree. Publish only verified summaries.
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
root="$PWD/analyses/external_methylomes"
py="$PWD/Fig4/env/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export EXTERNAL_BUILD_DIR
EXTERNAL_BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/oncotracer-public.XXXXXXXX")
trap 'rm -rf -- "$EXTERNAL_BUILD_DIR"' EXIT
echo "Temporary build $EXTERNAL_BUILD_DIR"

case "${1:---compare}" in
    --compare|--publish) ;;
    --download) python "$root/scripts/acquire.py" --workers 3 tables ONT_TMP GSE280090 GSE304784 GSE209865 GSE237874; exit ;;
    *) echo "Usage: bash analyses/external_methylomes/run.sh [--download|--compare|--publish]" >&2; exit 2 ;;
esac
run_analysis() { "$py" "$root/scripts/$1.py" "${@:2}"; }
run_analysis catalog
run_analysis cohorts
run_analysis probe_audit
# Each independently scheduled branch writes different tables and temporary files.
(run_analysis molecules && run_analysis split_reads) &
molecule_job=$!
run_analysis motifs --prepare &
window_job=$!
run_analysis coordinates
run_analysis decode
run_analysis markers
wait "$window_job"
run_analysis motifs &
motif_job=$!
run_analysis transfer
wait "$motif_job"
wait "$molecule_job"
run_analysis validate --hash
if [[ "${1:-}" == "--publish" ]]; then
    mkdir -p "$root/results"
    cp "$EXTERNAL_BUILD_DIR"/results/*.tsv "$root/results/"
else
    diff -qr "$root/results" "$EXTERNAL_BUILD_DIR/results"
    echo "All external tables reproduced byte for byte."
fi
