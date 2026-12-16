#!/usr/bin/env bash
# Reconstruct accessible CpG counts using the same coordinate conversion as Figure 5.
set -euo pipefail
cd "$(dirname "$0")/.."
export EXTERNAL_BUILD_DIR="$PWD/Fig7/work/public"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ref=analyses/external_methylomes
if [[ ! -s "$EXTERNAL_BUILD_DIR/work/coordinate_grid.npy" || ! -s "$EXTERNAL_BUILD_DIR/work/hg19.idx" || ! -s "$EXTERNAL_BUILD_DIR/work/grch38.idx" ]]; then
  Fig4/env/bin/python "$ref/scripts/coordinates.py"
fi
Fig4/env/bin/python "$ref/scripts/decode.py"
cmp "$ref/results/mapping.tsv" "$EXTERNAL_BUILD_DIR/results/mapping.tsv"
echo "Public CpG counts match the mapping audit for Figure 5"
# The four fixed early batches are independent of later archive arrivals.
Fig4/env/bin/python -u - <<'PUBLIC_BAMS'
import sys
sys.path.insert(0, 'analyses/external_methylomes/scripts')
from concurrent.futures import ThreadPoolExecutor
from molecules import prepare, samples

with ThreadPoolExecutor(4) as pool:
    list(pool.map(prepare, samples))
PUBLIC_BAMS
