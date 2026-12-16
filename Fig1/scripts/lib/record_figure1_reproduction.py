#!/usr/bin/env python3
"""Record a completed canonical build only after scientific and regression checks."""
import datetime as dt,json,sys
from pathlib import Path
from paper_data import PAPER,PROV,stamp,write_json
from methylation_sources import sources

def main():
    validation=json.loads((PROV/'validation.json').read_text())
    _,callset=sources()
    tests=[PAPER/'analyses/Fig1'/name for name in ['reproduction_regression_tests.log','reproduction_sturgeon_tests.log']]
    for log in tests:
        lines=log.read_text().splitlines()
        if not any(line=='OK' or line.startswith('OK (skipped=') for line in lines):raise ValueError('Regression checks did not pass: '+str(log))
    write_json(PROV/'reproduction.json',dict(status='complete',methylation_callset=callset,completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),command='bash Fig1/make_figure1.sh '+(sys.argv[1] if len(sys.argv)>1 else '--resume'),entrypoint=stamp(PAPER/'Fig1/make_figure1.sh'),numbered_steps=[stamp(p) for p in sorted((PAPER/'Fig1').glob('[0-9][0-9]_*.sh'))],scripts=[stamp(p) for p in sorted((PAPER/'scripts').rglob('*')) if p.is_file() and p.suffix in {'.py','.sh','.R'} and '__pycache__' not in p.parts],scientific_validation=stamp(PROV/'validation.json'),regression_checks=[stamp(p) for p in tests],score_recalculation=stamp(PROV/'ont_score_recalculation.json'),ffpe_comparison=stamp(PROV/'ffpe_ichorcna_comparison.json'),artifacts=[stamp(PAPER/'Fig1'/('Figure_1.'+ext)) for ext in ['pdf','svg','png']]))
    print('Canonical reproduction receipt:',PROV/'reproduction.json')
if __name__=='__main__':main()
