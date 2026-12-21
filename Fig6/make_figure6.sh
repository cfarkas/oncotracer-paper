#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$PWD/Fig4/env/bin/python"
mkdir -p Fig6/{legends,provenance}
exec 9>Fig5/work/publish.lock
flock 9
case "${1:-render}" in
  --check) exec "$py" Fig6/scripts/validate.py ;;
  render) ;;
  *) echo "Use bash Fig6/run_analysis.sh to recompute the measurements." >&2; exit 2 ;;
esac
"$py" Fig6/scripts/molecules.py
bash run_settings/paper_figures/export.sh Fig6
"$py" Fig6/scripts/validate.py
"$py" Fig6/scripts/channel_review.py
