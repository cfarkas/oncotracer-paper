#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/common.sh"
exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/resource_figure_step.py" "$@"
