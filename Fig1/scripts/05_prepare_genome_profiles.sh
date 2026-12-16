#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/common.sh"
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/paper_data.py" profiles "$@"
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/selected_profiles.py" "$@"
exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/all_cohort_coverage.py" "$@"
