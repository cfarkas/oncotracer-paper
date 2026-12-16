#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$PWD/Fig4/env/bin/python"
mkdir -p Supp6/{legends,provenance}
exec 9>Fig5/work/publish.lock
flock 9
case "${1:-render}" in
  --check) exec "$py" Supp6/scripts/validate_depth.py ;;
  render) ;;
  *) echo "Use bash Fig5/make_figure5.sh --recompute for the shared methylation inputs." >&2; exit 2 ;;
esac
"$py" Supp6/scripts/depth_figure.py
bash run_settings/paper_figures/export.sh Supp6
"$py" Supp6/scripts/validate_depth.py
