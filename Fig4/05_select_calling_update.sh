#!/usr/bin/env bash
set -Eeuo pipefail
# A technical calling update requires complete evidence and a matched refinement test.
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 8>"$FIG4_ROOT/cpg_calling/.publication_update.lock"
flock 8
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/06_audit_classifier_identity.py" --require-complete
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/11_assess_publication_callset.py"
"$FIG4_ROOT/env/bin/python" - "$FIG4_ROOT" <<'PY'
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);base=root/'cpg_calling'
assessment=json.loads((base/'source_data/publication_callset_assessment.json').read_text())
if assessment['status']=='retain_original_calls':
 if (base/'inputs/publication_selection.json').exists():raise ValueError('Previously accepted evidence no longer satisfies its criteria')
 print('Original callset retained; see the completed technical assessment.')
else:
 if assessment['status']!='eligible_for_technical_update':raise ValueError('Unexpected calling assessment')
 version=root/'reference_refinement/caller_versions'/assessment['caller_label']
 subprocess.run([sys.executable,str(version/'run_all.py'),'--prepare','--run','--workers','8'],check=True)
 subprocess.run([sys.executable,str(base/'scripts/10_validate_publication_overlay.py')],check=True)
 subprocess.run([sys.executable,str(base/'scripts/11_assess_publication_callset.py'),'--accept'],check=True)
PY
