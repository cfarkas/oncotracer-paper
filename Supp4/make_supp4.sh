#!/usr/bin/env bash
set -Eeuo pipefail
supp4=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$supp4/../Supp3/make_supp3.sh" "${1:---supplement-only}"
