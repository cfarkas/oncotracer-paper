#!/usr/bin/env python3
"""Run the Supplementary Figure 1 screen and publish its native classification report."""
import argparse,json,subprocess,sys
from pathlib import Path
SUPP1=Path(__file__).resolve().parents[2];PAPER=SUPP1.parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--scan',action='store_true',help='Read completed BAMs; default reclassifies the latest verified evidence export')
p.add_argument('--threads',type=int,default=4)
p.add_argument('--status',action='store_true')
p.add_argument('--report-only',action='store_true')
p.add_argument('--inventory-only',action='store_true')
p.add_argument('--watch',action='store_true')
p.add_argument('--rescan',action='store_true')
p.add_argument('--control-match-window',type=int,default=500)
p.add_argument('--source',choices=['current','benchmark'],default='current')
a=p.parse_args()
if a.threads<1 or a.control_match_window<0:p.error('Threads must be positive; comparison window cannot be negative')
if a.source!='current':p.error('Use an explicit completed-BAM manifest with Supp1/fusion_analysis.py for benchmark inputs; current benchmarks are independent')
if a.status:
 from inspect_fusion_progress import inspect
 inspect();raise SystemExit(0)
if not a.report_only:
 cmd=[sys.executable,'-u',str(SUPP1/'fusion_analysis.py'),'--paper',str(PAPER),'--outdir',str(SUPP1/'results'),'--exclude-libraries',str(SUPP1/'inputs/study_exclusions.tsv'),'--control-match-window',str(a.control_match_window),'--threads',str(a.threads)]
 scan=a.scan or a.watch or a.rescan or a.inventory_only or not (SUPP1/'results/latest/run_manifest.json').exists()
 if not scan:cmd+=['--reclassify-export',str((SUPP1/'results/latest').resolve())]
 if a.inventory_only:cmd+=['--inventory-only']
 if a.watch:cmd+=['--watch']
 if a.rescan:cmd+=['--rescan']
 print('Supplementary Figure 1 command:',__import__('shlex').join(cmd),flush=True)
 result=subprocess.run(cmd)
 if result.returncode:raise SystemExit(result.returncode)
if not a.inventory_only:
 from fusion_report import report
 report('current')
