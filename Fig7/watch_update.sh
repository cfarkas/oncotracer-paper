#!/usr/bin/env bash
# Enter the build queue once. The worker exits after the complete ONT WGS plate is verified.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p Fig7/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if ! tmux has-session -t '=fig7_update' 2>/dev/null; then
    tmux new-session -d -s fig7_update -c "$PWD" 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; Fig4/env/bin/python -u Fig7/scripts/update_public.py complete --watch >>Fig7/logs/update_complete.log 2>&1; echo $? > Fig7/logs/update_complete.exit'
fi
Fig4/env/bin/python Fig7/scripts/update_public.py complete --status
