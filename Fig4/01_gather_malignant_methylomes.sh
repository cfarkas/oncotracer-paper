#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MALIGNANT_SCRIPTS="$FIG4_ROOT/blood_menet/malignant_20261122/scripts"
MODE=${1:-help}
if (( $# )); then shift; fi
case "$MODE" in
  prepare) exec "${FIG4_BASE_PYTHON:-python3}" "$MALIGNANT_SCRIPTS/01_prepare_malignant_collection.py" "$@" ;;
  download|resume) exec "${FIG4_BASE_PYTHON:-python3}" "$MALIGNANT_SCRIPTS/02_download_malignant_collection.py" "$@" ;;
  benchmark|test-downloads) exec "${FIG4_BASE_PYTHON:-python3}" "$MALIGNANT_SCRIPTS/04_benchmark_downloads.py" "$@" ;;
  audit) exec "${FIG4_BASE_PYTHON:-python3}" "$MALIGNANT_SCRIPTS/03_audit_malignant_collection.py" "$@" ;;
  status) exec "${FIG4_BASE_PYTHON:-python3}" "$MALIGNANT_SCRIPTS/02_download_malignant_collection.py" --status "$@" ;;
  plan) exec "${FIG4_BASE_PYTHON:-python3}" "$MALIGNANT_SCRIPTS/02_download_malignant_collection.py" --plan "$@" ;;
  *) cat <<'EOF'
Additional malignant methylomes; keeps the current blood/marrow collection.
  ./Fig4/01_gather_malignant_methylomes.sh prepare --destination /full/path/to/dir --additional-bytes 1000000000000
  ./Fig4/01_gather_malignant_methylomes.sh plan
  ./Fig4/01_gather_malignant_methylomes.sh benchmark --probe-only
  ./Fig4/01_gather_malignant_methylomes.sh benchmark --seconds 90 --connections-per-file 4
  ./Fig4/01_gather_malignant_methylomes.sh download --download-engine aria2c --workers 6 --connections-per-file 1 --archive-threads 4
  ./Fig4/01_gather_malignant_methylomes.sh resume --retry-failed
  ./Fig4/01_gather_malignant_methylomes.sh status
  ./Fig4/01_gather_malignant_methylomes.sh audit
Benchmark requires the collection to be stopped; it uses bounded temporary test copies.
--download-engine range retains the previous downloader.
Budget counts genuinely new payload bytes before 7-Zip compression. Existing data stays in place.
EOF
  ;;
esac
