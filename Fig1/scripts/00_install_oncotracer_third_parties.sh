#!/usr/bin/env bash
# Default is an idempotent dependency check. --install restores missing locked environments.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/common.sh"
exec "$FIGURE_PYTHON" "$SCRIPT_DIR/lib/install_tools.py" "$@"
