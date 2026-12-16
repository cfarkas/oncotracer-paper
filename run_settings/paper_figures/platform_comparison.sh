#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=Fig4/env/bin/python
dir=run_settings/paper_figures
case "${1:-}" in
  --recompute)
    "$py" "$dir/multimodal_diagnosis.py"
    "$py" "$dir/unpaired_diagnosis.py" ;;
  "") ;;
  *) echo "Usage: bash $dir/platform_comparison.sh [--recompute]" >&2; exit 2 ;;
esac
"$py" "$dir/supplementary_tables.py"
"$py" "$dir/validate_platform.py"

