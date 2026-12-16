#!/usr/bin/env python3
"""Reproduce measured resource panels from the queued benchmark or its explicit preview."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from paper_data import PAPER
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preview',action='store_true');a=p.parse_args()
control=Path(os.environ['BENCHMARK_CONTROL']);script=control/'paper_resource_figure.py'
cmd=[sys.executable,str(script)]
if a.preview:
 recordings=sorted((control/'preview/20261109T034440Z').glob('*/run_manifest.json'))
 if not recordings:raise SystemExit('Preview recordings unavailable')
 for r in recordings:cmd+=['--recording',str(r.parent)]
 cmd+=['--preview']
else:
 receipt=control/'launched.json'
 if not receipt.exists():raise SystemExit('Final raw-read benchmark has not launched. Use --preview for the existing measured resource preview.')
 run=json.loads(receipt.read_text());cmd+=['--recording',str(Path(run['recording']).parent)]
cmd+=['--output',str(PAPER/'Fig1/resources')]
subprocess.run(cmd,check=True)
