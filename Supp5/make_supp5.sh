#!/usr/bin/env bash
set -Eeuo pipefail
supp_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
paper_dir=$(dirname -- "$supp_dir")
fig_python=${FIGURE_PYTHON:-"$paper_dir/Fig4/env/bin/python"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mode=${1:-}
case "$mode" in
    --verify-only) exec "$fig_python" "$supp_dir/scripts/validate.py" ;;
    --recompute)
        "$fig_python" "$paper_dir/run_settings/paper_figures/single_layer_variants.py"
        "$fig_python" "$paper_dir/run_settings/paper_figures/single_layer_diagnosis.py" ;;
    ""|--recompute-depth) ;;
    *) echo "Usage: bash Supp5/make_supp5.sh [--recompute|--recompute-depth|--verify-only]" >&2; exit 2 ;;
esac
if [[ "$mode" == --recompute || "$mode" == --recompute-depth ]]; then
    depth="$paper_dir/analyses/depth_benchmark/scripts"
    "$fig_python" "$paper_dir/analyses/external_methylomes/scripts/transfer.py" --reuse
    "$fig_python" "$depth/binary_benchmarks.py"
    "$fig_python" "$depth/depth_benchmark.py"
    "$fig_python" "$depth/validate.py"
fi
"$fig_python" "$supp_dir/scripts/render.py"
bash "$paper_dir/run_settings/paper_figures/export.sh" Supp5
exec "$fig_python" "$supp_dir/scripts/validate.py"

