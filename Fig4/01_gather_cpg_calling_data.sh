#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR="$FIG4_ROOT/cpg_calling/tools/pip_cache"
if [[ "${1:-}" == --verify-only ]]; then
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/gather_dorado_sup52_models.py" --verify-only
 bash "$FIG4_ROOT/00_check_cpg_calling.sh"
 exec "$FIG4_ROOT/cpg_calling/tools/rockfish/env/bin/python" "$FIG4_ROOT/cpg_calling/raw_data/public_validation/gather_controls.py" --verify-only
fi
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/gather_dorado_sup52_models.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/00_setup_requant.py"
if [[ ! -f "$FIG4_ROOT/cpg_calling/raw_data/requant/models/provenance.json" ]]; then
 "$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/01_prepare_requant_models.py"
fi
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/01_verify_requant_models.py"
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/setup_rockfish.py"
if [[ ! -x "$FIG4_ROOT/cpg_calling/tools/pod5_env/bin/python" ]]; then
 "$FIG4_ROOT/env/bin/python" -m venv --system-site-packages "$FIG4_ROOT/cpg_calling/tools/pod5_env"
fi
"$FIG4_ROOT/cpg_calling/tools/pod5_env/bin/python" -m pip install --disable-pip-version-check --no-input pod5==0.3.39
bash "$FIG4_ROOT/00_check_cpg_calling.sh"
"$FIG4_ROOT/cpg_calling/tools/rockfish/env/bin/python" "$FIG4_ROOT/cpg_calling/raw_data/public_validation/gather_controls.py"
