#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/blood_menet/scripts/04_validate.py" "$@"
