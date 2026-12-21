#!/usr/bin/env bash
# Recompute from the existing local inputs. This script makes no network requests.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
export PYTHONPATH="$PWD/Supp7/scripts:$PWD/Fig5/scripts"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Temporary files hold subject-specific CpG counts. Use a new private directory per run.
ALLTF_TMP=$(mktemp -d -t oncotracer-motifs.XXXXXXXX)
export ALLTF_TMP
trap 'rm -rf -- "$ALLTF_TMP"' EXIT

for stage in inputs match_sites contrasts position_audit robustness lineage_check profiles contact_tracks reporting validate; do
    printf '\nRunning %s\n' "$stage"
    Fig4/env/bin/python -u "Supp7/factor_screen/$stage.py"
done
