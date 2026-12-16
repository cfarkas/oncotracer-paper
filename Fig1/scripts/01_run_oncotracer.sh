#!/usr/bin/env bash
# The existing queue owns cleanup and launch after current FFPE merge and verified stable 3.0.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/common.sh"
exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/benchmark_step.py" "$@"
