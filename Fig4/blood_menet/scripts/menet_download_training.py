#!/usr/bin/env python3
"""Prepare downloaded blood references and retrain the MEnet-inspired model."""
import argparse, contextlib, datetime, fcntl, hashlib, json, os, resource, subprocess, sys, threading, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEFAULTS=dict(epochs=80,minimum_epochs=15,patience=12,steps_per_epoch=75,batch_size=64,
              max_features=12000,mixtures=48,validation_mixtures=24,final_seeds=3,seed=20261127,
              strategies=['coverage_flat','coverage_hierarchy','value_only'])


def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--prepare',action='store_true',help='prepare a new frozen reference snapshot without training (default)')
    mode.add_argument('--run',action='store_true',help='prepare and train; Figure 4 is never overwritten')
    mode.add_argument('--report-only',type=Path,help='recreate reports for a completed run')
    p.add_argument('--output','--resume',dest='output',type=Path,help='existing frozen run to resume, or a new output directory')
    p.add_argument('--registry',type=Path,default=ROOT/'blood_menet/reference_registry')
    p.add_argument('--skip-download-preparation',action='store_true',help='use only already prepared seed/registry matrices')
    p.add_argument('--device',default='cpu',help='cpu or an explicit cuda:N; occupied GPUs are refused')
    p.add_argument('--threads',type=int,default=2,help='CPU thread and affinity limit')
    p.add_argument('--memory-gb',type=float,default=24,help='RAM limit in GiB for this process, not the whole server')
    p.add_argument('--log-every',type=int,default=10,help='print a batch progress line this often')
    for key,value in DEFAULTS.items():
        if key=='strategies':
            p.add_argument('--strategies',nargs='+',choices=value,help='architectures; default: all three')
        else:p.add_argument('--'+key.replace('_','-'),type=int,help=f'default for new runs: {value}')
    return p


def gpu_check(device,runner=subprocess.run):
    if device=='cpu':return None
    import re
    if not re.fullmatch(r'cuda:\d+',device):raise ValueError('Use --device cpu or cuda:N')
    index=device.split(':')[1]
    query=runner(['nvidia-smi','--id='+index,'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    gpu,free=[x.strip() for x in query.stdout.strip().split(',')]
    apps=runner(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    occupied=[line for line in apps.stdout.splitlines() if line.split(',')[0].strip()==gpu]
    if occupied:raise ValueError('GPU is occupied; leave sequencing running and use CPU or wait. Active: '+'; '.join(occupied))
    if float(free)<6000:raise ValueError('Less than 6 GB free on the selected GPU; use CPU or wait')
    return dict(device=device,uuid=gpu,free_MiB=float(free))


def configure_resources(args):
    if args.threads<1 or args.memory_gb<4 or args.log_every<1:raise ValueError('Use positive threads/log interval and at least 4 GiB RAM')
    if args.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    elif os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,''):
        raise ValueError('Unset CUDA_VISIBLE_DEVICES and select the physical device with --device cuda:N')
    else:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]=str(args.threads)
    cpus=sorted(os.sched_getaffinity(0))
    if args.threads>len(cpus):raise ValueError('Requested threads exceed allowed CPUs')
    selected=cpus[-args.threads:];os.sched_setaffinity(0,set(selected))
    if os.getpriority(os.PRIO_PROCESS,0)<15:os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
    limit=int(args.memory_gb*1024**3)
    if args.device=='cpu':
        old=resource.getrlimit(resource.RLIMIT_AS)[1]
        limit=min(limit,old) if old!=resource.RLIM_INFINITY else limit
        resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    return dict(cpu_threads=args.threads,cpu_affinity=selected,ram_budget_GiB=args.memory_gb,
                device=args.device,gpu=gpu_check(args.device) if args.run else None,
                scheduling='nice 15, idle I/O in shell launcher',cpu_limit='affinity and numerical-library threads')


class Tee:
    def __init__(self,console,log):self.console=console;self.log=log
    def write(self,value):self.console.write(value);self.log.write(value);self.log.flush();return len(value)
    def flush(self):self.console.flush();self.log.flush()
    def isatty(self):return False


def protect_figure():
    from refined_common import stamp
    return [stamp(ROOT/path) for path in ['Figure_4.pdf','Figure_4.png','Figure_4.svg','index.html',
        'Supplementary_Table_Figure_4.csv','legends/Figure_4_caption.txt','provenance/blood_model_display.json'] if (ROOT/path).is_file()]


def science_config(args,previous=None):
    values={k:getattr(args,k) if getattr(args,k) is not None else (previous or DEFAULTS)[k] for k in DEFAULTS}
    for k,v in values.items():
        if k!='strategies' and v<1:raise ValueError(k+' must be positive')
    if len(set(values['strategies']))!=len(values['strategies']):raise ValueError('Duplicate strategies')
    if values['minimum_epochs']>values['epochs']:raise ValueError('--minimum-epochs exceeds --epochs')
    if values['batch_size']<2 or values['max_features']<100:raise ValueError('Use batch size >=2 and max features >=100')
    if values['validation_mixtures']<8:raise ValueError('Use at least 8 validation mixtures per coverage sample')
    if previous is not None and values!=previous:raise ValueError('Training settings changed; use a NEW output directory for a different experiment')
    for k,v in values.items():setattr(args,k,v)
    return values


def watchdog(args,stop):
    # CUDA reserves large virtual address spaces: cap physical RSS instead.
    while not stop.wait(5):
        with open('/proc/self/status') as handle:
            rss=next(int(line.split()[1])*1024 for line in handle if line.startswith('VmRSS:'))
        if rss>args.memory_gb*1024**3:
            print('ERROR: training exceeded the configured RAM budget; increase --memory-gb only when safe.',file=sys.stderr,flush=True)
            os._exit(137)


def execute(args):
    from refined_common import load_npz,stamp,verify,write_json,now
    import incremental_references as registry
    oldfile=args.output/'provenance/run_configuration.json'
    old=json.loads(oldfile.read_text()) if oldfile.exists() else None
    config=science_config(args,old['settings'] if old else None)
    protected=protect_figure();started=time.monotonic()
    print('MEnet-inspired blood/marrow retraining',flush=True)
    print('Output: '+str(args.output),flush=True)
    print(f'Resources: {args.threads} CPU threads, {args.memory_gb:g} GiB RAM budget, device {args.device}',flush=True)
    print('Figure 4 stays unchanged. New runs discover references; resumed runs keep their frozen inputs.',flush=True)
    if not old and not args.skip_download_preparation:
        from menet_reference_import import prepare_known_downloads
        prepare_known_downloads(registry_dir=args.registry)
    prep=registry.prepare(args.output,registry=args.registry)
    print(f"[ready] {prep['fitting_profiles']} fitting profiles from {len(prep['fitting_studies'])} studies; {prep['added_profiles']} newly admitted profiles",flush=True)
    for reason,count in sorted(prep['pending_by_reason'].items()):print(f'[catalog] {count:,} objects: {reason}',flush=True)
    if not old:
        names=['menet_download_training.py','menet_model_experiment.py','menet_reference_import.py',
               'incremental_references.py','retraining_common.py','refined_common.py','11_train_refined_models.py','16_train_coverage_robust.py']
        sources=[stamp(HERE/name) for name in names]+[stamp(ROOT/'18_retrain_menet.sh')]
        incumbents=[]
        for fold in range(3):
            folder=registry.BASE/'models'/f'fine_coverage_flat_fold{fold}_seed{20261122+fold}'
            incumbents.extend(stamp(folder/name) for name in ['training.json','features.npz','weights.pt'])
        inputs=[stamp(args.output/'inputs/references.npz'),stamp(registry.BASE/'inputs/patients.npz')]
        identity=hashlib.sha256(json.dumps(dict(settings=config,sources=sources,inputs=inputs,incumbents=incumbents),sort_keys=True).encode()).hexdigest()
        old=dict(created_at=now(),settings=config,identity=identity,sources=sources,inputs=inputs,incumbents=incumbents,
                 archived_code=registry.archive_code(args.output,sources),reference_snapshot=stamp(args.output/'provenance/incremental_reference_preparation.json'))
        write_json(oldfile,old)
    else:
        print('[resume] Verifying frozen inputs, code and comparison models',flush=True)
        for item in old['sources']+old['inputs']+old['incumbents']:verify(item)
        verify(old['reference_snapshot'])
    args.identity=old['identity']
    write_json(args.output/'status.json',dict(stage='prepared',updated_at=now(),fitting_profiles=prep['fitting_profiles'],resources=args.resources))
    if args.run:
        import numpy,scipy,pandas,torch
        torch.set_num_threads(args.threads);torch.set_num_interop_threads(min(2,args.threads));torch.use_deterministic_algorithms(True)
        from menet_model_experiment import run,report
        write_json(args.output/'provenance/environment.json',dict(python=sys.version,numpy=numpy.__version__,scipy=scipy.__version__,pandas=pandas.__version__,torch=torch.__version__,resources=args.resources))
        if (args.output/'fit_complete.json').exists():
            for folder in (args.output/'models').iterdir():
                if (folder/'training.json').exists():
                    receipt=json.loads((folder/'training.json').read_text());verify(receipt['weights']);verify(receipt['features']);verify(receipt['epoch_log'])
            result=report(args.output)
        else:
            print('[training] Loading frozen matrices; first model begins after marker selection',flush=True)
            ref=load_npz(args.output/'inputs/references.npz');patient=load_npz(registry.BASE/'inputs/patients.npz')
            result=run(args,ref,patient)
        print('[complete] Selected strategy: '+result['selected_strategy'],flush=True)
        print('[complete] Candidate for review: '+str(result['candidate_for_review'])+'; see index.html and comparison.json',flush=True)
    for item in protected:verify(item)
    write_json(args.output/'provenance/last_launch.json',dict(completed_at=now(),seconds=time.monotonic()-started,resources=args.resources,
        peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,figure4_verified_unchanged=protected))
    write_json(args.output/'status.json',dict(stage='complete' if args.run else 'prepared',updated_at=now(),figure4_changed=False))
    if not args.run:
        import shlex
        print('Ready. To train THIS snapshot:',flush=True)
        print('bash Fig4/18_retrain_menet.sh --run --output '+shlex.quote(str(args.output)),flush=True)
        print('To include later downloads, omit --output and start a NEW run.',flush=True)


def main(argv=None):
    p=parser();args=p.parse_args(argv)
    if args.report_only:
        args.output=args.report_only.resolve();args.device='cpu'
    else:args.output=(args.output or ROOT/'blood_menet/menet_retraining_runs'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')).resolve()
    # Never write an experiment into a published analysis or a reference directory.
    protected=[ROOT,ROOT/'blood_menet',ROOT/'blood_menet/retrained_20261123',ROOT/'blood_menet/fine_reference_expansion_20261125',ROOT/'blood_menet/refined_20261121',args.registry.resolve()]
    if args.output in protected or any(args.output.is_relative_to(x) for x in protected[2:]):p.error('Choose a separate experiment output directory')
    if any(args.output.is_relative_to(ROOT/x) for x in ['raw_data','source_data','provenance','scripts','env']):p.error('Choose a separate experiment output directory')
    try:args.resources=configure_resources(args)
    except (ValueError,subprocess.SubprocessError,FileNotFoundError) as e:p.error(str(e))
    args.output.mkdir(parents=True,exist_ok=True)
    for name in ['logs','cache','figures','provenance','source_data','models']:(args.output/name).mkdir(exist_ok=True)
    with (args.output/'.training.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:p.error('Another process is using this experiment directory')
        with (args.output/'logs/training.log').open('a',buffering=1) as log:
            stop=threading.Event();threading.Thread(target=watchdog,args=(args,stop),daemon=True).start()
            try:
                with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
                    if args.report_only:
                        if not (args.output/'fit_complete.json').exists():raise ValueError('Run is not complete; use --run --output to resume')
                        from menet_model_experiment import report
                        report(args.output)
                    else:execute(args)
            except KeyboardInterrupt:
                (args.output/'status.json').write_text(json.dumps(dict(stage='interrupted',updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),figure4_changed=False))+'\n')
                print('Stopped. Completed fits are reusable; an unfinished fit restarts from its seed.',file=sys.stderr)
                return 130
            except Exception as e:
                (args.output/'status.json').write_text(json.dumps(dict(stage='failed',error=str(e),updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),figure4_changed=False))+'\n')
                import traceback
                traceback.print_exc(file=log)
                print('ERROR: '+str(e)+'; details: '+str(args.output/'logs/training.log'),file=sys.stderr)
                return 1
            finally:stop.set()
    return 0


if __name__=='__main__':raise SystemExit(main())
