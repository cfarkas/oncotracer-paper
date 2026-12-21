#!/usr/bin/env bash
# Redraw with no network or access to clinical files. Domain analyses require the original inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
mkdir -p Supp7/{work,subpanels,provenance}
python_bin=Fig4/env/bin/python
pdf_python=${FIGURE_PDF_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python}
# Recover missing maps from the archived contact ranges. Public accession
# inputs are separate from the protected study methylation calls.
remap_domains() {
    "$python_bin" Supp7/scripts/hic_ranges.py
    "$python_bin" Supp7/scripts/hic_ranges.py --geo GSE222679
    "$python_bin" Supp7/scripts/hic_ranges.py --geo GSE243299
    "$python_bin" Supp7/scripts/domain_maps.py
    "$python_bin" Supp7/scripts/domain_methylation.py
    "$python_bin" Supp7/scripts/pooled_domains.py
    "$python_bin" Supp7/scripts/check_data.py
}
case "${1:-redraw}" in
    --domains)
        for step in sources features boundaries measure contact_comparators public_inputs combined hi_c_domains blood_counts blood_tests examples; do
            "$python_bin" "Supp7/scripts/$step.py"
        done
        remap_domains
        ;;
    --external)
        for step in contact_comparators public_inputs combined hi_c_domains blood_counts blood_tests examples; do
            "$python_bin" "Supp7/scripts/$step.py"
        done
        remap_domains
        ;;
    --blood)
        for step in blood_counts blood_tests examples; do
            "$python_bin" "Supp7/scripts/$step.py"
        done
        remap_domains
        ;;
    --positions|--screen|redraw) ;;
    *) echo "Usage: $0 [--domains|--external|--blood|--positions|--screen]" >&2; exit 2 ;;
esac
if [[ "${1:-redraw}" != "redraw" && "${1:-redraw}" != "--screen" || ! -s Supp7/position_results/example_profiles.tsv ]]; then
    "$python_bin" Supp7/scripts/domain_positions.py
fi
"$python_bin" Supp7/scripts/verify_positions.py
if [[ "${1:-redraw}" != "redraw" ]]; then
    bash Supp7/factor_screen/run.sh
else
    "$python_bin" Supp7/factor_screen/validate.py
fi
"$python_bin" Supp7/scripts/figure.py
"$pdf_python" run_settings/paper_figures/export_profile_panels.py Supp7
"$python_bin" Supp7/scripts/report.py
"$python_bin" run_settings/paper_figures/verify_profile_outputs.py Supp7
