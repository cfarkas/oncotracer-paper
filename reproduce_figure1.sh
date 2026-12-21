#!/usr/bin/env bash
# Preserve the original command name while using the current numbered steps.
set -Eeuo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/reproduce_fig1.sh" "$@"
