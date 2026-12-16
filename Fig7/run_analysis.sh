#!/usr/bin/env bash
# Full analytical rebuild from local study inputs and the fixed public data subset.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p Fig7/{logs,work,source_data,provenance}
exec 8>Fig7/work/rebuild.lock
flock -n 8 || { echo 'Figure 7 analysis already running' >&2; exit 1; }
run() {
    local stage=$1
    shift
    printf '%s  %s\n' "$(date '+%F %T')" "$stage"
    "$@" >"Fig7/logs/$stage.log" 2>&1 || { tail -n 18 "Fig7/logs/$stage.log" >&2; return 1; }
}
# Generate the public coordinate grid and decode the four ONT batches using Figure 5.
run prepare_public bash Fig7/prepare_public.sh
for stage in atlas supercells pooled_regions calibrate; do
    run "$stage" python -u "Fig7/scripts/$stage.py"
done
PY=Fig4/env/bin/python
run regions "$PY" -u Fig7/scripts/regional_counts.py
run external "$PY" -u Fig7/scripts/regional_counts.py --external
for stage in associations cns_inputs check_cns haplotypes block_features loci switches sensitivity; do
    run "$stage" "$PY" -u "Fig7/scripts/$stage.py"
done
run workflow_data "$PY" -u Fig7/scripts/workflow_data.py
bash Fig7/make_figure7.sh
