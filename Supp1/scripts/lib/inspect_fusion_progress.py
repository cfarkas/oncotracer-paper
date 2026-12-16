#!/usr/bin/env python3
"""Read the Supp1 service receipt and latest exported state."""
import json,subprocess
from pathlib import Path
SUPP1=Path(__file__).resolve().parents[2]
def inspect(export=False):
 value={'root':str(SUPP1)}
 for name,path in [('launch',SUPP1/'provenance/launch.json'),('report',SUPP1/'provenance/current_report.json')]:
  if path.exists():value[name]=json.loads(path.read_text())
 if value.get('launch',{}).get('unit'):
  text=subprocess.check_output(['systemctl','--user','show',value['launch']['unit'],'-p','ActiveState','-p','SubState','-p','MainPID','-p','ExecMainStatus'],text=True)
  value['service']=dict(line.split('=',1) for line in text.splitlines() if '=' in line)
 print(json.dumps(value,indent=2));return value
if __name__=='__main__':inspect()
