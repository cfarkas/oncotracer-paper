#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ! -x "$FIG4_ROOT/env/bin/python" ]]; then
  "${FIG4_BASE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/bin/python}" -m venv --system-site-packages "$FIG4_ROOT/env"
  "$FIG4_ROOT/env/bin/python" -m pip install -r "$FIG4_ROOT/inputs/requirements.txt"
  FIG4_NANOMIX_SRC="$FIG4_ROOT/inputs/references/nanomix-0.2.0.tar.gz"
  if [[ ! -f "$FIG4_NANOMIX_SRC" ]]; then
    curl -fL --retry 2 -o "$FIG4_NANOMIX_SRC" https://files.pythonhosted.org/packages/source/n/nanomix/nanomix-0.2.0.tar.gz
  fi
  "$FIG4_ROOT/env/bin/python" - "$FIG4_NANOMIX_SRC" <<'PY'
import hashlib,sys
assert hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()=='adfd7a40a286cc93eba7f0bbffb433153b404ea488c703dd6bc375735bff9d53'
PY
  "$FIG4_ROOT/env/bin/python" -m pip install --no-deps "$FIG4_NANOMIX_SRC"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/scripts/00_environment.py"
"$FIG4_ROOT/env/bin/python" -m unittest discover -s "$FIG4_ROOT/tests" -v > "$FIG4_ROOT/logs/scientific_tests.log" 2>&1
