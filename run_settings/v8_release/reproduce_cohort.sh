#!/usr/bin/env bash
# Run after the original paper analyses. Inputs and outputs stay on the study server.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ONCOTRACER_BIN="${ONCOTRACER_BIN:-oncotracer}"
if [[ ! -f ../../Fig8/composition/results/coverage.tsv ]]; then
    echo "This analysis requires the study workspace. For the simulated example run bash example.sh from the repository root." >&2
    exit 1
fi
if [[ -z "${ONCOTRACER_MODEL:-}" ]]; then
    ONCOTRACER_MODEL=$("$ONCOTRACER_BIN" cohort --fetch-only)
fi
export ONCOTRACER_MODEL
python3 cohorts.py
"$ONCOTRACER_BIN" cohort --samples private/all.tsv --outdir private/wheel \
    --contrast ALL AML --discovery GSE280090 --pooled --cell-contrast ALL Control \
    --model "$ONCOTRACER_MODEL" --jobs "${JOBS:-2}"
python3 verify.py private/wheel/results
python3 standalone.py
