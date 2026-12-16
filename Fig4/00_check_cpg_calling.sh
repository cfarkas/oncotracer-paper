#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/00_setup_requant.py" --verify-only
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/setup_rockfish.py" --verify-only
"$FIG4_ROOT/cpg_calling/tools/pod5_env/bin/python" -c 'import pod5,pysam; print("POD5",pod5.__version__,"pysam",pysam.__version__)'
dorado --version
samtools --version | head -n 2
modkit --version
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/01_verify_requant_models.py"
