#!/usr/bin/env bash
# Current-run CNS rescue attempts; does not change primary CNA thresholds.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/common.sh"
exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/ichor_fallback_workflow.py" "$@"
