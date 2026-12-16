#!/usr/bin/env bash
# Start or resume the November intake and the paper refresh on this analysis server.
set -euo pipefail
intake_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
paper_dir=$(cd -- "$intake_dir/../.." && pwd)
state_dir="$intake_dir/state"
figure_python="$paper_dir/Fig4/env/bin/python"
native_python="$paper_dir/raw_data/ONT/oncotracer-env/bin/python"
pod5_python="$paper_dir/../tools/ont-pod5-env/bin/python"
refit_dir="$paper_dir/Fig4/blood_strategies/post_download_refit"

mkdir -p "$state_dir"
exec 9>"$state_dir/.launch.lock"
flock 9
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
if [[ ! -f "$state_dir/pooled_inputs.json" ]]; then
    "$figure_python" "$intake_dir/prepare_inputs.py"
fi
"$figure_python" "$intake_dir/register_metadata.py"

start_worker() {
    local unit="$1"
    shift
    local -a recovery=()
    if [[ "$unit" == oncotracer-nov2026-pooled ]]; then
        recovery+=(--property=RestartPreventExitStatus=78)
    fi
    if systemctl --user is-active --quiet "$unit.service"; then
        return
    fi
    if [[ "$(systemctl --user show "$unit.service" -p LoadState --value)" == loaded ]]; then
        systemctl --user start "$unit.service"
    else
        systemd-run --user --unit="$unit" --working-directory="$paper_dir" \
            --property=Restart=on-failure --property=RestartSec=90 --property=Nice=5 "${recovery[@]}" \
            --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OPENBLAS_NUM_THREADS=1 \
            --setenv=OMP_NUM_THREADS=2 --setenv="PATH=$PATH" "$@"
    fi
}

if [[ ! -f "$state_dir/paper_raw_archive.json" ]]; then
    start_worker oncotracer-nov2026-raw-archive "$pod5_python" -u "$intake_dir/archive_inputs.py"
fi
if [[ ! -f "$state_dir/oncotracer_completed.json" ]]; then
    start_worker oncotracer-nov2026-resources "$native_python" "$intake_dir/prepare_resources.py"
    start_worker oncotracer-nov2026-pooled "$figure_python" -u "$intake_dir/run_cohort.py"
fi
if [[ ! -f "$state_dir/features/all_eight.json" ]]; then
    start_worker oncotracer-nov2026-cpg-features "$figure_python" -u "$intake_dir/measure_clinical.py"
fi
if [[ ! -f "$refit_dir/run_20261204/publication_complete.json" ]]; then
    start_worker fig4-refit-after-downloads "$figure_python" -u "$refit_dir/after_downloads.py"
fi
if [[ ! -f "$state_dir/paper_complete.json" ]]; then
    start_worker oncotracer-nov2026-paper "$figure_python" -u "$intake_dir/update_paper.py"
fi

