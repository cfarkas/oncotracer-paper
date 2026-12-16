#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_MONITOR_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "${FIG4_BASE_PYTHON:-$FIG4_MONITOR_ROOT/env/bin/python}" -u "$FIG4_MONITOR_ROOT/scripts/training_dashboard.py" "$@"
