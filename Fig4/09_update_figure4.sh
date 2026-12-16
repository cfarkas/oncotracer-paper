#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -eq 2 && $1 == --candidate ]]; then
  # An explicitly supplied legacy run can be audited before comparing the full cohort panel.
  "$FIG4_ROOT/env/bin/python" - "$FIG4_ROOT" "$2" <<'PY'
from pathlib import Path
import json,sys
root,candidate=map(lambda p:Path(p).resolve(),sys.argv[1:])
sys.path.insert(0,str(root/'scripts'))
if (candidate/'provenance/decision_rule.json').is_file():
    from blood_strategy_publication import checked_decision
    decision=checked_decision(candidate)[1]
    print('Historical blood benchmark:',decision['adopted'],flush=True)
elif (candidate/'provenance/run_configuration.json').is_file():
    from autoencoder_nnls_publication import checked_decision
    checked_decision(candidate)
    print('Verified the candidate autoencoder feature-selection run.',flush=True)
elif (candidate/'report_complete.json').is_file():
    from blood_model_selection import assessment
    print('Candidate promotion assessment:',assessment.promotion_decision(candidate)['eligible'],flush=True)
else:
    raise ValueError('Unrecognized completed candidate directory: '+str(candidate))
PY
elif [[ $# -gt 0 ]]; then
  echo 'Usage: bash Fig4/09_update_figure4.sh [--candidate COMPLETED_RUN]' >&2
  exit 2
fi
exec bash "$FIG4_ROOT/make_figure4.sh" --render-only
