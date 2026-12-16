#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ERYTHROID_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FIG4_ERYTHROID_DEFAULT_MANIFEST="$FIG4_ERYTHROID_ROOT/blood_menet/reference_correction_20261124/reference_search/additional_downloads_v2.csv"
FIG4_ERYTHROID_OPTIONS=()
FIG4_ERYTHROID_ADD_DEFAULT=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --core-only) FIG4_ERYTHROID_ADD_DEFAULT=0; shift;;
    --additional-manifest) FIG4_ERYTHROID_ADD_DEFAULT=0; FIG4_ERYTHROID_OPTIONS+=("$1" "$2"); shift 2;;
    *) FIG4_ERYTHROID_OPTIONS+=("$1"); shift;;
  esac
done
if [[ "$FIG4_ERYTHROID_ADD_DEFAULT" == 1 && -f "$FIG4_ERYTHROID_DEFAULT_MANIFEST" ]]; then
  FIG4_ERYTHROID_OPTIONS+=(--additional-manifest "$FIG4_ERYTHROID_DEFAULT_MANIFEST")
fi
"${FIG4_BASE_PYTHON:-$FIG4_ERYTHROID_ROOT/env/bin/python}" -u \
  "$FIG4_ERYTHROID_ROOT/blood_menet/scripts/36_gather_erythroid_references.py" "${FIG4_ERYTHROID_OPTIONS[@]}"
