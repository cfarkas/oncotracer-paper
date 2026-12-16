#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/common.sh"
"$FIGURE_PYTHON" "$SCRIPT_DIR/lib/analyze_models.py" "$@"
exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/ffpe_cna_map.py"
