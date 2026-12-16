#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${FIG4_DOWNLOAD_PYTHON:-python3}"
ACTION="${1:-status}"
if (( $# )); then shift; fi
case "$ACTION" in
  prepare) exec "$PYTHON" "$HERE/scripts/prepare_reference_expansion.py" --collection brain "$@" ;;
  download) exec "$PYTHON" "$HERE/scripts/download_reference_expansion.py" --collection brain "$@" ;;
  status|plan) exec "$PYTHON" "$HERE/scripts/download_reference_expansion.py" --collection brain "--$ACTION" "$@" ;;
  *) echo "Usage: $0 {prepare|download|status|plan} [--destination /full/path/to/dir] [options]" >&2; exit 2 ;;
esac
