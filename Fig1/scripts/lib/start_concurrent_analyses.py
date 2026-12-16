#!/usr/bin/env python3
"""Launch the Figure 1 methylation analysis without opening terminal windows."""
from pathlib import Path
import os,subprocess
paper=Path(os.environ.get('PAPER_ROOT',Path(__file__).resolve().parents[3]));scripts=paper/'scripts'
for unit,script,arguments,log,quota,memory in [
 ('oncotracer-paper-methylation-20261109','02_marlin_sturgeon.sh',['--threads','4'],paper/'analyses/Fig1/methylation/classifiers-20261109.log',800,'64G')]:
 active=subprocess.run(['systemctl','--user','is-active','--quiet',unit+'.service']).returncode==0
 if active:print(unit,'already running');continue
 show=subprocess.run(['systemctl','--user','show',unit+'.service','--property=LoadState,Result,ExecMainStartTimestamp'],capture_output=True,text=True)
 props=dict(x.split('=',1) for x in show.stdout.splitlines() if '=' in x)
 if props.get('ExecMainStartTimestamp'):print(unit,'has a previous execution; inspect it before restarting');continue
 log.parent.mkdir(parents=True,exist_ok=True)
 subprocess.run(['systemd-run','--user','--unit='+unit,'--property=Nice=10','--property=CPUQuota='+str(quota)+'%','--property=MemoryMax='+memory,'--property=IOSchedulingClass=best-effort','--property=IOSchedulingPriority=7','--property=StandardOutput=append:'+str(log),'--property=StandardError=inherit','/bin/bash',str(scripts/script),*arguments],check=True)
 print(unit,'started; log:',log)
