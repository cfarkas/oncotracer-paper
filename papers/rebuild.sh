#!/bin/bash
# Regenerate the proof from the existing read-only study and reviewed suggestions.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
V=LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python
M=Fig4/env/bin/python
"$V" papers/scripts/layout.py
for plate in Supp1 Supp2 Supp4; do
    "$M" papers/scripts/evidence.py "$plate"
done
for plate in Fig5 Fig6 Supp6; do
    "$M" papers/scripts/plots.py "$plate"
done
for plate in Supp3 Supp5; do
    "$M" papers/scripts/diagrams.py "$plate"
done
"$M" papers/scripts/abstract.py
"$V" papers/scripts/publish.py all
"$V" papers/scripts/check.py
"$V" papers/scripts/compare.py
bash papers/scripts/journals.sh
