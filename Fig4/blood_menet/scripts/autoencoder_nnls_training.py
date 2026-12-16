#!/usr/bin/env python3
"""Train a supervised feature selector; update Figure 4 only after a verified NNLS win."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
import resource
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
import menet_download_training as runtime

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEFAULTS=dict(epochs=60,minimum_epochs=12,patience=10,steps_per_epoch=50,batch_size=64,max_features=12000,
    mixtures=48,validation_mixtures=16,final_seeds=3,seed=20261128,hidden=128,latent=32,
    reconstruction_weight=.5,sparsity_weight=.02,keep_fractions=[.25,.5,.75,1.],error=10.,false_positive=10.)


def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--prepare',action='store_true',help='freeze currently ready references, without training (default)')
    mode.add_argument('--run',action='store_true',help='train, evaluate and produce reports; resume verified completed fits')
    p.add_argument('--update-figure',action='store_true',help='after --run, update Figure 4 only if all relative benchmark gates pass')
    p.add_argument('--preflight',action='store_true',help='also check all donor partitions, marker selection and sparse test coverage, without optimizer updates')
    p.add_argument('--output','--resume',dest='output',type=Path,help='new experiment directory, or the same frozen run to resume')
    p.add_argument('--registry',type=Path,default=ROOT/'blood_menet/reference_registry')
    p.add_argument('--skip-download-preparation',action='store_true',help='admit existing curated bundles only; skip the known-download adapters')
    p.add_argument('--device',default='cpu',help='cpu or cuda:N; an occupied GPU is refused')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--memory-gb',type=float,default=24,help='process memory budget in GiB')
    p.add_argument('--log-every',type=int,default=10,help='batch progress interval; every epoch is logged')
    for key,value in DEFAULTS.items():
        kw=dict(help='new-run default: '+str(value))
        if isinstance(value,list):kw.update(type=float,nargs='+')
        else:kw['type']=type(value)
        flags=['--'+key.replace('_','-')]
        if key=='false_positive': flags.append('--false_positive')
        if key=='error': kw['help']='maximum positive-mixture per-cell MAE in percentage points for support (default 10)'
        if key=='false_positive': kw['help']='maximum absent-cell false-positive rate in percent for support (default 10); a false call is >5%% allocation'
        p.add_argument(*flags,**kw)
    return p


def settings(args,old=None):
    value={k:getattr(args,k) if getattr(args,k) is not None else (old or DEFAULTS)[k] for k in DEFAULTS}
    for k,v in value.items():
        if k=='keep_fractions':
            if not v or len(set(v))!=len(v) or any(not 0<f<=1 for f in v):raise ValueError('Use unique --keep-fractions in (0,1]')
        elif k in ['error','false_positive']:
            if not 0<=v<=100:raise ValueError(k+' must be between 0 and 100 percent')
        elif not v>0:raise ValueError(k+' must be positive')
    if value['minimum_epochs']>value['epochs']:raise ValueError('Minimum epochs exceeds epoch budget')
    if value['batch_size']<2 or value['max_features']<100 or value['validation_mixtures']<8:raise ValueError('Require batch >=2, markers >=100 and inner mixtures >=8')
    if old is not None and value!=old:raise ValueError('Scientific settings changed; choose a NEW --output directory')
    for k,v in value.items():setattr(args,k,v)
    return value


def display_identity(root=ROOT):
    from refined_common import read_tsv
    display=json.loads((root/'provenance/blood_model_display.json').read_text())
    rows=read_tsv(root/'source_data/blood_model_update/patient_projections.tsv')
    data=dict(method=display['display_method'],experiment=display['experiment'],
              bars=sorted((r['sample'],r['cell_type'],float(r['nnls_fraction'])) for r in rows))
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def snapshot_incumbent(output):
    from refined_common import stamp
    display=json.loads((ROOT/'provenance/blood_model_display.json').read_text())
    if display['display_method'] not in ['NNLS_matched_coverage_flat','AE_selected_NNLS']:
        raise ValueError('Current Figure 4 method requires a matching benchmark adapter: '+display['display_method'])
    folder=Path(display['experiment'])
    paths=[]
    for fold in range(3):
        if display['display_method']=='AE_selected_NNLS':
            paths.extend([folder/'models'/f'fold{fold}'/'selected_features.npz',folder/'provenance'/f'fold{fold}.json'])
        else:
            base=folder/'models'/f'fine_coverage_flat_fold{fold}_seed{20261122+fold}'
            paths.extend([base/'features.npz',base/'training.json'])
    snapshot=output/'inputs/incumbent';snapshot.mkdir(parents=True,exist_ok=True)
    for src,name in [(ROOT/'provenance/blood_model_display.json','display.json'),
        (ROOT/'source_data/blood_model_update/patient_projections.tsv','patient_projections.tsv'),
        (ROOT/'source_data/blood_model_update/cell_palette.tsv','cell_palette.tsv')]:
        shutil.copy2(src,snapshot/name);paths.append(snapshot/name)
    return dict(experiment=str(folder),display_identity=display_identity(),files=[stamp(p) for p in paths])


def preflight(args,ref,patient,incumbent):
    import numpy as np
    import autoencoder_nnls_experiment as engine
    classes=sorted(set(ref['fine'][engine.previous.eligible(ref)]));rows=[]
    for fold in range(3):
        outer,train,inner,test=engine.previous.fold_groups(ref,fold,args.seed+fold)
        features=engine.previous.marker_set(ref,patient,classes,train,args.max_features)
        old=engine.load_incumbent(incumbent,fold,classes,ref,test)
        data=engine.previous.simulate(ref,patient,classes,test,features,args.seed+20000+fold,8)
        good=engine.previous.good_mask(data['n'])
        row=dict(fold=fold,fitting_profiles=len(train),inner_profiles=len(inner),test_profiles=len(test),
            markers=len(features['ix']),available_fitting_classes=[c for c,b in zip(classes,features['supported']) if b],
            heldout_positive_classes=sorted(set(ref['fine'][test])),
            simulated_attempts=len(good),coverage_assessable=int(good.sum()),optimizer_updates=0)
        rows.append(row)
        print(f'[preflight] fold {fold+1}/3: {len(train)} fitting / {len(inner)} inner / {len(test)} held-out profiles; {len(features["ix"]):,} regions; {good.sum()}/{len(good)} attempts pass coverage',flush=True)
    engine.write_json(args.output/'provenance/preflight.json',dict(completed_at=engine.now(),folds=rows,training_started=False))


def execute(args):
    from refined_common import load_npz,stamp,verify,write_json,now
    import incremental_references as registry
    import autoencoder_nnls_experiment as engine
    oldpath=args.output/'provenance/run_configuration.json'
    old=json.loads(oldpath.read_text()) if oldpath.exists() else None
    config=settings(args,old['settings'] if old else None)
    print('\nFigure 4 | SUPERVISED AUTOENCODER → MEASURED-DATA NNLS',flush=True)
    print('Experiment: '+str(args.output),flush=True)
    print(f'Resources: {args.threads} CPU threads | {args.memory_gb:g} GiB RAM budget | {args.device}',flush=True)
    print('Three donor/study folds; inner selection only; two NNLS controls. Decoder values are never measured evidence.',flush=True)
    started=time.monotonic()
    if not old and not args.skip_download_preparation:
        from menet_reference_import import prepare_known_downloads
        prepare_known_downloads(registry_dir=args.registry)
    prep=registry.prepare(args.output,registry=args.registry)
    print(f'[references] {prep["fitting_profiles"]} fitting profiles, {len(prep["fitting_studies"])} studies',flush=True)
    for reason,count in sorted(prep['pending_by_reason'].items()):print(f'[not yet training-ready] {count:,} catalog objects: {reason}',flush=True)
    if old is None:
        incumbent=snapshot_incumbent(args.output)
        names=['autoencoder_nnls_training.py','autoencoder_nnls_experiment.py','menet_download_training.py',
            'menet_model_experiment.py','menet_reference_import.py','incremental_references.py','retraining_common.py',
            'refined_common.py','11_train_refined_models.py','16_train_coverage_robust.py']
        sources=[stamp(HERE/n) for n in names]+[stamp(ROOT/'19_train_autoencoder_nnls.sh'),stamp(ROOT/'scripts/autoencoder_nnls_publication.py')]
        inputs=[stamp(args.output/'inputs/references.npz'),stamp(registry.BASE/'inputs/patients.npz')]
        identity=hashlib.sha256(json.dumps(dict(settings=config,sources=sources,inputs=inputs,incumbent=incumbent,policy=engine.POLICY),sort_keys=True).encode()).hexdigest()
        old=dict(kind=engine.KIND,created_at=now(),identity=identity,settings=config,policy=engine.POLICY,sources=sources,inputs=inputs,
            incumbent=incumbent,incumbents=incumbent['files'],archived_code=registry.archive_code(args.output,sources),
            reference_snapshot=stamp(args.output/'provenance/incremental_reference_preparation.json'))
        write_json(oldpath,old)
    else:
        if old['kind']!=engine.KIND:raise ValueError('This directory belongs to a different experiment')
        for item in old['sources']+old['inputs']+old['incumbents']:verify(item)
        verify(old['reference_snapshot'])
        print('[resume] Frozen references, comparator and source checksums verified',flush=True)
    args.identity=old['identity']
    if args.preflight or (args.run and not (args.output/'fit_complete.json').exists()):
        print('[input] Loading frozen reference and sample matrices',flush=True)
        ref=load_npz(args.output/'inputs/references.npz');patient=load_npz(registry.BASE/'inputs/patients.npz')
        if args.preflight:preflight(args,ref,patient,old['incumbent']['experiment'])
    if args.run:
        import numpy,scipy,pandas,torch
        torch.set_num_threads(args.threads);torch.set_num_interop_threads(min(2,args.threads));torch.use_deterministic_algorithms(True)
        write_json(args.output/'provenance/environment.json',dict(python=sys.version,numpy=numpy.__version__,scipy=scipy.__version__,pandas=pandas.__version__,torch=torch.__version__,resources=args.resources))
        if (args.output/'fit_complete.json').exists():decision=engine.report(args.output)
        else:decision=engine.run(args,ref,patient,old['incumbent']['experiment'])
        # Release large reference matrices before a rendering subprocess.
        if 'ref' in locals():del ref,patient
        import gc;gc.collect()
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
        if args.update_figure:
            if decision['eligible']:
                print('[figure] Gates passed. Rechecking current figure and starting transactional rebuild.',flush=True)
                subprocess.run(['bash',str(ROOT/'09_update_figure4.sh'),'--candidate',str(args.output)],check=True)
            else:
                write_json(args.output/'figure_update.json',dict(status='retained',reason='relative benchmark gates failed',updated_at=now()))
                print('[figure] Current figure kept; no gate is relaxed automatically.',flush=True)
        print('[report] '+str(args.output/'index.html'),flush=True)
    else:
        print('\nREADY — no training has started. Train this frozen snapshot:',flush=True)
        print('bash Fig4/19_train_autoencoder_nnls.sh --run --update-figure --output '+shlex.quote(str(args.output)),flush=True)
        print('For later downloads, omit --output to create a NEW snapshot.',flush=True)
    write_json(args.output/'provenance/last_launch.json',dict(completed_at=now(),elapsed_seconds=time.monotonic()-started,
        peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,resources=args.resources))
    write_json(args.output/'status.json',dict(stage='complete' if args.run else 'prepared',updated_at=now(),
        update_requested=args.update_figure,figure_update=str(args.output/'figure_update.json') if (args.output/'figure_update.json').exists() else None))


def main(argv=None):
    p=parser();args=p.parse_args(argv)
    if args.update_figure and not args.run:p.error('--update-figure requires --run')
    args.output=(args.output or ROOT/'blood_menet/autoencoder_nnls_runs'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')).resolve()
    # Protect current analyses, catalogs and application code from mistaken output paths.
    allowed=ROOT/'blood_menet/autoencoder_nnls_runs'
    if args.output==ROOT or args.output==ROOT/'blood_menet' or (args.output.is_relative_to(ROOT) and not args.output.is_relative_to(allowed)):
        p.error('Within Fig4, place runs under blood_menet/autoencoder_nnls_runs/')
    if args.output.exists() and any(args.output.iterdir()) and not (args.output/'provenance/run_configuration.json').exists() and not (args.output/'provenance/incremental_reference_preparation.json').exists():
        p.error('Choose an empty output directory or a prepared autoencoder run')
    try:args.resources=runtime.configure_resources(args)
    except (ValueError,subprocess.SubprocessError,FileNotFoundError) as e:p.error(str(e))
    for name in ['logs','cache','figures','provenance','source_data','models']:(args.output/name).mkdir(parents=True,exist_ok=True)
    with (args.output/'.training.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:p.error('Another process is using this experiment')
        with (args.output/'logs/training.log').open('a',buffering=1) as log:
            stop=threading.Event();threading.Thread(target=runtime.watchdog,args=(args,stop),daemon=True).start()
            try:
                with contextlib.redirect_stdout(runtime.Tee(sys.stdout,log)),contextlib.redirect_stderr(runtime.Tee(sys.stderr,log)):execute(args)
            except KeyboardInterrupt:
                from refined_common import write_json,now
                write_json(args.output/'status.json',dict(stage='interrupted',updated_at=now()))
                print('Stopped. Resume with the same --output; completed selectors are reused, unfinished ones restart from seed.',file=sys.stderr);return 130
            except Exception as e:
                from refined_common import write_json,now
                write_json(args.output/'status.json',dict(stage='failed',updated_at=now(),error=str(e)))
                import traceback;traceback.print_exc(file=log)
                print('ERROR: '+str(e)+'; details: '+str(args.output/'logs/training.log'),file=sys.stderr);return 1
            finally:stop.set()
    return 0


if __name__=='__main__':raise SystemExit(main())
