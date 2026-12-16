"""Decode completed pilot callsets, with bounded CPU and reference-memory use."""
import argparse
import concurrent.futures
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
BASE=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--wait-for-ready',action='store_true');args=p.parse_args()
 with (BASE/'source_data/pilot_manifest.tsv').open() as f:samples=[r['sample'] for r in csv.DictReader(f,delimiter='\t')]
 def run(sid):
  dest=BASE/'pilot'/sid
  while not (dest/'dorado_moves.json').exists():
   if not args.wait_for_ready:return dict(sample=sid,status='awaiting_dorado')
   time.sleep(5)
  cmd=[sys.executable,str(BASE/'scripts/04_export_dorado.py'),'--samples',sid]
  with (BASE/'logs'/('export_'+sid+'.log')).open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
  result=dict(sample=sid,status='complete' if r.returncode==0 else 'failed',returncode=r.returncode)
  print(result,flush=True);return result
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(run,samples))
 (BASE/'source_data/dorado_export_batch.json').write_text(json.dumps(results,indent=2)+'\n')
 if any(r['status']=='failed' for r in results):raise SystemExit(1)
if __name__=='__main__':main()
