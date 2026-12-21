#!/usr/bin/env bash
# A short, local example of the Figure 4 and 8 analyses.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --public ) ]]; then
    echo "Usage: bash example.sh [--public]"
    exit 2
fi
envdir=".example-env"
wheel="https://github.com/cfarkas/oncotracer/releases/download/v8.0.0/oncotracer-8.0.0-py3-none-any.whl"

if [[ ! -x "$envdir/bin/python" ]]; then
  python3 -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else "Please use Python 3.10 to 3.13.")'
  python3 -m venv "$envdir"
fi
if ! "$envdir/bin/python" -c 'from importlib.metadata import version; import sklearn, scipy, pyarrow, pandas, numpy, matplotlib, pysam; assert version("oncotracer") == "8.0.0"' 2>/dev/null; then
  "$envdir/bin/python" -m pip install --disable-pip-version-check "oncotracer[cohort] @ $wheel"
fi

if [[ "${1:-}" == --public ]]; then
  for program in g++ curl; do
    command -v "$program" >/dev/null || { echo "Please install $program and the zlib development headers."; exit 1; }
  done
  "$envdir/bin/python" -c 'import openpyxl' 2>/dev/null || "$envdir/bin/python" -m pip install "openpyxl>=3.1,<4"
  echo "Reproducing the public Figure 8 analysis. The first run downloads about 14 GB."
  exec "$envdir/bin/python" -u analyses/external_methylomes/scripts/public_figure8.py GSE280090
fi

echo "Generating 12 simulated blood samples."
"$envdir/bin/python" example.py demo/inputs
"$envdir/bin/oncotracer" cohort --samples demo/inputs/samples.tsv --outdir demo \
    --cell-contrast B-rich Monocyte-rich --contrast B-rich Monocyte-rich
echo "Open demo/results/Blood17_fractions_1.pdf for cell estimates."
echo "See demo/results/factor_tests.tsv for the methylation comparisons."
