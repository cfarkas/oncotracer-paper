#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "${FIG4_BASE_PYTHON:-python3}" "$FIG4_ROOT/scripts/audit_blood_collection.py" "$@"
