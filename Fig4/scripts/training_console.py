"""Immediate, verbose terminal supervision; scientific code stays in the worker."""
import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
import training_status as status


def option(args,name,default=None):
    for i,a in enumerate(args):
        if a==name and i+1<len(args):return args[i+1]
        if a.startswith(name+'='):return a.split('=',1)[1]
    return default


def emit(message):
    print('['+dt.datetime.now().strftime('%H:%M:%S')+'] '+message,flush=True)


def heartbeat(data):
    e=data.get('eta',{});r=data.get('resources',{});cur=data.get('current',{})
    eta=status.duration(e.get('low_seconds'))+' – '+status.duration(e.get('high_seconds')) if e.get('seconds') is not None else e.get('basis','Estimating')
    mem=f"{r['rss_gib']:.2f} GiB" if r.get('rss_gib') is not None else 'initializing' if data.get('active') else 'not running'
    gpu=f"{r.get('gpu_utilization',0):.0f}% / {r.get('gpu_used_gib',0):.1f} GiB" if r.get('gpu_name') else 'pending measurement'
    emit(f"{data.get('stage','preparing')} | fits {data.get('completed_fits',0)}/{data.get('total_fits',19)} | elapsed {status.duration(data.get('elapsed_seconds'))} | ETA {eta}")
    emit(f"  {cur.get('model','Reference preparation / loading')} | epoch {cur.get('epoch','—')}/{cur.get('max_epochs','—')} | batch {cur.get('step','—')}/{cur.get('steps_per_epoch','—')} | RAM {mem} | GPU {gpu}")


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--dashboard',action='store_true');p.add_argument('--heartbeat',type=float,default=10)
    p.add_argument('--plain',action='store_true')
    extra,args=p.parse_known_args()
    worker=status.ROOT/'blood_menet/scripts/46_train_incremental_references.py'
    if '--help' in args or '-h' in args:
        print('Live display options: --dashboard (open local dashboard), --heartbeat SECONDS (default 10), --plain.\n',flush=True)
        return subprocess.call([sys.executable,str(worker),*args])
    if extra.heartbeat<1:p.error('--heartbeat must be at least one second')
    output=option(args,'--output') or option(args,'--assess-only')
    if not output:
        output=str(status.RUNS/dt.datetime.now().strftime('%Y%m%dT%H%M%S'))
        args+=['--output',output]
    output=Path(output).expanduser().resolve();(output/'logs').mkdir(parents=True,exist_ok=True)
    with (output/'.console.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('This run already has an active console supervisor: '+str(output))
        old=status.load(output/'launch.json')
        if status.alive(old.get('worker_pid'),output):raise SystemExit('This training worker is already running. Use 17_monitor_blood_training.sh --watch.')
        return supervise(output,args,extra,worker)


def supervise(output,args,extra,worker):
    color=sys.stdout.isatty() and not extra.plain
    print(('\033[1;36m' if color else '')+'\n╭──────────────────────────────────────────────────────────────╮\n│  FIGURE 4   ·   Blood / marrow reference training            │\n╰──────────────────────────────────────────────────────────────╯'+('\033[0m' if color else ''),flush=True)
    emit('Run: '+output.name);emit('Output: '+str(output))
    emit('Console log: '+str(output/'logs/training.log'))
    emit('Mode: '+('training and assessment' if '--run' in args else 'assessment only' if '--assess-only' in args else 'prepare snapshot only'))
    emit('Starting Python / PyTorch; loading references can take a minute. Heartbeats remain active.')
    configuration={k:option(args,'--'+k.replace('_','-'),v) for k,v in dict(device='cuda:0',threads=4,epochs=120,patience=16,steps_per_epoch=75,batch_size=64).items()}
    configuration={k:int(v) if k!='device' else v for k,v in configuration.items()}
    if '--recipes' in args:
        recipe_args=args[args.index('--recipes')+1:];configuration['recipes']=[]
        for value in recipe_args:
            if value.startswith('-'):break
            configuration['recipes'].append(value)
    emit('Resources: '+str(configuration['threads'])+' CPU threads; '+configuration['device']+'; epoch ceiling '+str(configuration['epochs'])+' with early stopping.')
    status.write(status.ROOT/'provenance/training_dashboard_follow.json',dict(updated_at=status.utc(),run=str(output)))
    launch=dict(started_at=status.utc(),mode='train' if '--run' in args else 'assess' if '--assess-only' in args else 'prepare',supervisor_pid=os.getpid(),configuration=configuration,command=[sys.executable,str(worker),*args])
    status.write(output/'launch.json',launch)
    if extra.dashboard:
        from training_dashboard import start_background
        try:
            url=start_background(run=output);emit('Visual dashboard: '+url)
            if os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'):
                subprocess.Popen(['xdg-open',url],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        except (OSError,RuntimeError) as error:emit('Dashboard unavailable: '+str(error)+'. Terminal logging continues.')
    logfile=(output/'logs/training.log').open('a',buffering=1)
    logfile.write('\n'+status.utc()+' '+json.dumps(launch['command'])+'\n')
    child=subprocess.Popen(launch['command'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,
                           start_new_session=True,env=dict(os.environ,PYTHONUNBUFFERED='1'))
    launch['worker_pid']=child.pid;status.write(output/'launch.json',launch)
    emit('Worker PID: '+str(child.pid)+'; no download or existing analysis is stopped by this launcher.')
    def follow():
        for line in child.stdout:
            text='['+dt.datetime.now().strftime('%H:%M:%S')+'] '+line.rstrip('\n')
            logfile.write(text+'\n');print(text,flush=True)
    reader=threading.Thread(target=follow,daemon=True);reader.start()
    interrupted=False;previous_cpu=None;previous_time=None
    try:
        while child.poll() is None:
            data=status.snapshot(output,include_gpu=True)
            cpu=data['resources'].get('cpu_seconds');now=time.monotonic()
            if previous_cpu is not None and cpu is not None:
                data['resources']['cpu_percent']=100*max(0,cpu-previous_cpu)/max(.001,now-previous_time)
            previous_cpu,previous_time=cpu,now
            status.write(output/'monitoring.json',data)
            with (output/'logs/progress.jsonl').open('a') as eventlog:
                eventlog.write(json.dumps({k:data.get(k) for k in ['updated_at','stage','current','resources','eta','completed_fits','total_fits']})+'\n')
            heartbeat(data)
            try:child.wait(timeout=extra.heartbeat)
            except subprocess.TimeoutExpired:pass
    except KeyboardInterrupt:
        interrupted=True;emit('Stopping this training worker; completed fits and logs are retained.')
        try:os.killpg(child.pid,signal.SIGINT)
        except ProcessLookupError:pass
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=15)
    finally:
        reader.join(timeout=5);child.stdout.close();logfile.close()
    code=child.returncode
    status.write(output/'run_exit.json',dict(finished_at=status.utc(),returncode=code,interrupted=interrupted,
                 message='Stopped by user' if interrupted else 'Completed' if code==0 else 'Worker failed; see logs/training.log'))
    data=status.snapshot(output,include_gpu=True);status.write(output/'monitoring.json',data)
    emit('Finished: '+data['state']+' | '+str(output))
    if code==0 and '--run' in args:
        emit('Report: '+str(output/'figures/Training_comparison.pdf'))
        emit('Figure decision: '+('eligible for update' if data['decision'].get('eligible') else 'current figure retained'))
    elif code:emit('The error is saved in '+str(output/'logs/training.log'))
    return 130 if interrupted else code

if __name__=='__main__':sys.exit(main())
