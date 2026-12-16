#!/usr/bin/env bash
set -Eeuo pipefail
SUPP1_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export SUPP1_ROOT
PAPER_ROOT=$(dirname -- "$SUPP1_ROOT")
export PAPER_ROOT
cd -- "$SUPP1_ROOT"
exec LocalDisk66e19dbc80814b23/anaconda3/bin/python -u "$SUPP1_ROOT/scripts/lib/fusion_job.py" "$@"
