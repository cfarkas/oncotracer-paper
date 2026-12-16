#!/usr/bin/env python3
"""Run the coarse CNS fallback, its resolution check and the selected-profile export."""
import argparse,json,subprocess,sys
from pathlib import Path
from paper_data import PAPER

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--workers',type=int,default=2,help='Concurrent samples; each native R fit uses four cores')
 p.add_argument('--samples',nargs='+',help='Exact included ONT codes; default: primary-CNA-ineligible CNS libraries')
 p.add_argument('--reuse-only',action='store_true',help='Require completed fits with verified input, asset and output receipts')
 a=p.parse_args();lib=Path(__file__).resolve().parent
 common=['--workers',str(a.workers)]+(['--reuse-only'] if a.reuse_only else [])
 native=[sys.executable,str(lib/'run_ichor_fallback.py')]
 first=native+['--bin-size','500000','--with-method-checks']+common
 if a.samples:first+=['--samples']+a.samples
 subprocess.run(first,check=True)
 selected=json.loads((PAPER/'analyses/Fig1/ichorcna_fallback/run_summary.json').read_text())['samples']
 second=[r['sample'] for r in selected if r['status']=='fit_complete_requires_output_QC' and r['role'] in {'CNS_fallback','negative_method_check'}]
 if second:subprocess.run(native+['--bin-size','1000000']+common+['--samples']+second,check=True)
 subprocess.run([sys.executable,str(lib/'evaluate_ichor_fallback.py')],check=True)
 subprocess.run([sys.executable,str(lib/'selected_profiles.py'),'--source','current'],check=True)
 print('CNS fallback and profile selection complete; rebuild steps 06, 07 and 09 for the figure.',flush=True)
if __name__=='__main__':main()
