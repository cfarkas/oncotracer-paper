#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/common.sh"
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/paper_data.py" metadata "$@"
exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/study_rows.py"
