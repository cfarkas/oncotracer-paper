#!/usr/bin/env bash
set -Eeuo pipefail
PAPER_ENTRY_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if (($#==0)); then set -- --resume; fi
exec bash "$PAPER_ENTRY_ROOT/Fig1/make_figure1.sh" "$@"
