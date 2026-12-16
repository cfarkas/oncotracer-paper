"""Read-only training status, resources and explicitly approximate ETA."""
import csv
import datetime as dt
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'blood_menet/incremental_runs'
RECIPES=['added_reference','absence_penalty','parent_penalty']
TITLES={'added_reference':'Neural weighting + NNLS','absence_penalty':'Absent-cell penalty','parent_penalty':'Lineage-aware penalty'}


def load(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError,OSError):return {} if default is None else default


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)


def utc():return dt.datetime.now(dt.timezone.utc).isoformat()


def seconds(value):
    try:return dt.datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()
    except (TypeError,ValueError,AttributeError):return None


def duration(value):
    if value is None:return '—'
    value=max(0,int(value));h,m=divmod(value//60,60)
    return f'{h}h {m:02d}m' if h else f'{m}m {value%60:02d}s'


def latest():
    paths=[p for p in RUNS.glob('*') if p.is_dir()]
    return max(paths,key=lambda p:p.stat().st_mtime) if paths else None


def alive(pid,run=None):
    if not pid:return False
    try:
        args=Path(f'/proc/{int(pid)}/cmdline').read_bytes().split(b'\0')
        if not any(a.endswith(b'/46_train_incremental_references.py') for a in args):return False
        if run is not None:
            supplied=next((os.fsdecode(a).split('=',1)[1] for a in args if a.startswith(b'--output=')),None)
            if b'--output' in args:supplied=os.fsdecode(args[args.index(b'--output')+1])
            if not supplied and b'--assess-only' in args:supplied=os.fsdecode(args[args.index(b'--assess-only')+1])
            return supplied is not None and Path(supplied).resolve()==Path(run).resolve()
        return True
    except (OSError,ValueError,IndexError):return False


def resource(pid,gpu=False):
    out={'rss_gib':None,'cpu_seconds':None,'host_used_gib':None,'host_available_gib':None}
    try:
        mem={a:int(b.split()[0]) for a,b in (l.split(':',1) for l in Path('/proc/meminfo').read_text().splitlines())}
        out.update(host_available_gib=mem['MemAvailable']/1024**2,
                   host_used_gib=(mem['MemTotal']-mem['MemAvailable'])/1024**2)
    except (OSError,KeyError,ValueError):pass
    if pid:
        try:
            fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            out['cpu_seconds']=(float(fields[11])+float(fields[12]))/os.sysconf('SC_CLK_TCK')
            out['rss_gib']=int(fields[21])*os.sysconf('SC_PAGE_SIZE')/1024**3
        except (OSError,ValueError,IndexError):pass
    if gpu:
        try:
            p=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
            parts=next(csv.reader(p.stdout.splitlines()))
            out.update(gpu_name=parts[0].strip(),gpu_utilization=float(parts[1]),gpu_used_gib=float(parts[2])/1024,gpu_total_gib=float(parts[3])/1024)
        except (OSError,subprocess.TimeoutExpired,ValueError,StopIteration,IndexError):pass
    return out


def epoch_rows(folder):
    try:
        with (folder/'epochs.tsv').open() as f:raw=list(csv.DictReader(f,delimiter='\t'))
    except (OSError,csv.Error):return []
    rows=[]
    for r in raw:
        try:
            loss=float(r['training_loss']);elapsed=float(r['elapsed_seconds'])
            value=float(r['validation_mean_TV']) if r.get('validation_mean_TV') else None
            if not math.isfinite(loss) or not math.isfinite(elapsed):continue
            rows.append(dict(epoch=int(r['epoch']),loss=loss,validation_pp=100*value if value is not None and math.isfinite(value) else None,elapsed_seconds=elapsed))
        except (ValueError,KeyError,TypeError):continue
    return rows


def plan(recipes):
    return [f'fine_fold{f}_{r}_{phase}' for f in range(3) for r in recipes for phase in ['inner','refit']]+['final']


def historical(name):
    if name=='final':name='fine_final_absence_penalty'
    for run in ['fine_reference_expansion_20261125','retrained_20261125']:
        receipt=load(ROOT/'blood_menet'/run/'models'/name/'training.json')
        if receipt:return receipt
    return {}


def estimate(fits,config,current,active):
    if not active:return dict(seconds=None,low_seconds=None,high_seconds=None,basis='Training is not running',confidence='unavailable')
    if all(f['complete'] for f in fits):
        return dict(seconds=None,low_seconds=None,high_seconds=None,basis='Fitting finished; donor checks, reporting and figure validation remain',confidence='finalizing')
    maxepochs=int(config.get('epochs',120));steps=int(config.get('steps_per_epoch',75));batch=int(config.get('batch_size',64))
    patience=int(config.get('patience',16));total=0.;observed=0;projected=0
    for fit in fits:
        if fit['complete']:continue
        hist=historical(fit['name']);epochs=fit['history']
        if epochs:
            rate=epochs[-1]['elapsed_seconds']/max(1,epochs[-1]['epoch']);observed+=1
        elif hist:
            rate=hist['elapsed_seconds']/max(1,hist['epochs_run'])*(steps/75)*(batch/64);projected+=1
        else:
            rate=8.0*(steps/75)*(batch/64);projected+=1
        if fit['name'].endswith('_inner'):
            budget=min(maxepochs,int(hist.get('epochs_run',maxepochs))+max(0,patience-8))
        else:
            budget=fit.get('target_epochs') or int(hist.get('best_epoch',maxepochs//2 or 1))
        done=epochs[-1]['epoch'] if epochs else 0
        if fit['name']==current.get('model'):
            done=max(done,(int(current.get('epoch',1))-1)+float(current.get('step',0))/max(1,steps))
        total+=max(0,budget-done)*rate
    # Past complete comparisons include ~1–3 minutes of non-training checks.
    total+=120
    return dict(seconds=round(total),low_seconds=round(total*.65),high_seconds=round(total*1.75),
                basis='Observed epoch speed plus previous full fits; early stopping and later folds can change this range',
                confidence='provisional',fits_with_current_timing=observed,fits_using_historical_timing=projected)


def snapshot(run=None,include_gpu=False):
    run=Path(run).resolve() if run else latest()
    if run is None:return dict(app='fig4-training',state='no_runs',stage='No run has been prepared',updated_at=utc(),fits=[],history=[])
    launch=load(run/'launch.json');current=load(run/'status_fine.json');policy=load(run/'provenance/policy_fine.json')
    prep=load(run/'provenance/incremental_reference_preparation.json');finish=load(run/'run_exit.json')
    pid=launch.get('worker_pid') or current.get('pid');active=alive(pid,run)
    config=policy.get('config',launch.get('configuration',{}));recipes=policy.get('recipes',config.get('recipes',RECIPES))
    selected=load(run/'provenance/fine_final_selection.json');fits=[]
    for name in plan(recipes):
        actual='fine_final_'+selected.get('selected_recipe','absence_penalty') if name=='final' else name
        folder=run/'models'/actual;receipt=load(folder/'training.json');rows=epoch_rows(folder)
        target=None
        if actual.endswith('_refit'):
            target=load(run/'models'/actual.replace('_refit','_inner')/'training.json').get('best_epoch')
        elif name=='final':target=selected.get('epochs')
        else:target=config.get('epochs',120)
        fits.append(dict(name=actual,label=actual.replace('fine_','').replace('_',' '),
                         complete=bool(receipt),running=active and current.get('model')==actual,
                         epochs=receipt.get('epochs_run',rows[-1]['epoch'] if rows else 0),target_epochs=target,
                         best_epoch=receipt.get('best_epoch'),elapsed_seconds=receipt.get('elapsed_seconds',rows[-1]['elapsed_seconds'] if rows else 0),
                         validation_pp=100*receipt['best_validation_mean_TV'] if receipt.get('best_validation_mean_TV') is not None else None,
                         history=rows))
    completed=sum(f['complete'] for f in fits);has_complete=(run/'report_complete.json').exists() and (run/'promotion_decision.json').exists()
    if active:state='running';stage=current.get('stage','importing_and_preparing')
    elif finish.get('returncode') not in (None,0):state='stopped' if finish.get('interrupted') else 'failed';stage=finish.get('message','Worker exited')
    elif has_complete:state='complete';stage='Complete'
    elif finish.get('returncode')==0 and launch.get('mode')=='prepare':state='prepared';stage='Reference snapshot ready'
    elif policy or prep or launch:state='stopped';stage='Stopped before first epoch' if not any(f['epochs'] for f in fits) else 'Stopped; completed fits retained'
    else:state='prepared';stage='Prepared'
    started=seconds(launch.get('started_at') or policy.get('started_at') or prep.get('created_at'))
    ended=seconds(finish.get('finished_at') or load(run/'report_complete.json').get('completed_at'))
    if state=='stopped' and not ended:
        paths=[run/n for n in ['status_fine.json','provenance/policy_fine.json','provenance/incremental_reference_preparation.json'] if (run/n).exists()]
        ended=max((p.stat().st_mtime for p in paths),default=time.time())
    elapsed=max(0,(time.time() if active else ended or time.time())-started) if started else None
    if not launch and not active and not any(f['epochs'] for f in fits):elapsed=None
    live=load(run/'monitoring.json');res=resource(pid if active else None,include_gpu)
    if not include_gpu:
        res.update({k:v for k,v in live.get('resources',{}).items() if k.startswith('gpu_')})
    eta=estimate(fits,config,current,active)
    log=run/'logs/training.log';tail=[]
    if log.exists():
        with log.open('rb') as f:f.seek(max(0,log.stat().st_size-12000));tail=f.read().decode(errors='replace').splitlines()[-35:]
    history=next((f['history'] for f in fits if f['running']),[])
    if not any(r['validation_pp'] is not None for r in history):
        history=next((f['history'] for f in reversed(fits) if any(r['validation_pp'] is not None for r in f['history'])),[])
    history_model=next((f['name'] for f in fits if history and f['history']==history),None)
    # A new invocation creates a new run, so this plans the full comparison.
    fresh=[dict(f,complete=False,history=[],target_epochs=config.get('epochs',120) if f['name'].endswith('_inner') else None) for f in fits]
    planned_eta=estimate(fresh,config,{},True) if state in ['stopped','prepared'] else None
    return dict(app='fig4-training',updated_at=utc(),run=str(run),run_name=run.name,state=state,stage=stage,active=active,pid=pid,
                current=current,configuration=config,prepared=prep,completed_fits=completed,total_fits=len(fits),
                progress_percent=100*completed/len(fits),elapsed_seconds=elapsed,eta=eta,resources=res,
                fits=fits,history=history,history_model=history_model,planned_eta=planned_eta,log_tail=tail,decision=load(run/'promotion_decision.json'),exit=finish,
                launch_command='cd '+str(ROOT.parent)+' && bash Fig4/16_update_blood_training.sh --run --update-figure --dashboard')
