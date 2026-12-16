#!/usr/bin/env bash
set -Eeuo pipefail
FIG1_STEP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PAPER_ROOT=$(cd -- "$FIG1_STEP_ROOT/.." && pwd)
source "$FIG1_STEP_ROOT/scripts/lib/common.sh"
cd -- "$PAPER_ROOT"
FIG1_REUSE_FLAGS=()
if [[ "${1:---verify-only}" != --resume ]]; then FIG1_REUSE_FLAGS+=(--reuse-only); fi
bash "$SCRIPT_DIR/05a_try_ichorcna.sh" "${FIG1_REUSE_FLAGS[@]}"
bash "$SCRIPT_DIR/05b_try_ffpe_ichorcna.sh" "${FIG1_REUSE_FLAGS[@]}"
