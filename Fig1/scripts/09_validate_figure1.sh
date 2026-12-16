#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/common.sh"
exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/validate_figure1.py" "$@"
