#!/usr/bin/env python3
"""Precompute a future fold with the unchanged trainer; publish complete fits atomically.

This is process scheduling only. Main-policy identities, splits, seeds, losses,
epoch selection and reference signatures remain unchanged. Never overwrite a
model directory already claimed by the main runner. Record separate resources.
"""
import argparse,ctypes,errno,gc,json,os,resource,time
from pathlib import Path
import torch
from retraining_common import module,load_npz,stamp,verify,write_json,now
RUN=module('24_compare_tape_nnls.py','prefit_hybrid_api')


def publish(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    # Linux renameat2(RENAME_NOREPLACE) prevents racing the main trainer.
    libc=ctypes.CDLL(None,use_errno=True)
    result=libc.renameat2(-100,os.fsencode(source),-100,os.fsencode(target),1)
    if result:
        number=ctypes.get_errno()
        if number==errno.EEXIST:return False
        raise OSError(number,os.strerror(number),str(target))
    return True


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=RUN.DEFAULT)
    p.add_argument('--task',choices=['broad','fine'],required=True);p.add_argument('--fold',type=int,choices=[0,1,2],required=True)
    a=p.parse_args();root=a.output.resolve();policy=json.loads((root/'inputs/policy.json').read_text())
    for item in policy['dependencies']+policy['inputs']:verify(item)
    work=root/'prefit'/f'{a.task}_fold{a.fold}'
    if work.exists():raise SystemExit('Prefit directory already exists; retain its provenance.')
    work.mkdir(parents=True);args=argparse.Namespace(**policy['config']);args.output=work
    args.identity=policy['identity'];args.reference_sha=policy['inputs'][0]['sha256']
    torch.set_num_threads(args.threads)
    if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();cpu=time.process_time()
    write_json(work/'launch.json',dict(started_at=now(),pid=os.getpid(),main_policy=stamp(root/'inputs/policy.json'),
                                     script=stamp(__file__),task=a.task,fold=a.fold,CPU_threads=args.threads,
                                     unchanged_training_identity=args.identity))
    ref=load_npz(RUN.SOURCE/'inputs/references.npz');patient=load_npz(RUN.SOURCE/'inputs/patients.npz')
    part=RUN.partition(ref,a.task,a.fold,20261122+a.fold)
    inner=RUN.stats_for(ref,part,part['train']);full=RUN.stats_for(ref,part,part['outer'])
    inner['classes']=full['classes']=part['classes']
    validation=RUN.simulated(ref,patient,part,inner,part['inner'],20261124+1000+a.fold,args.inner_mixtures)
    publications=[]
    for kind,tagkind in [('TAPE','TAPE'),('neural_weighting','neural')]:
        tag=f'{a.task}_fold{a.fold}_{tagkind}_inner'
        model,receipt=RUN.fit_model(ref,patient,part,inner,part['train'],validation,kind,tag,20261124+a.fold,args)
        best=receipt['best_epoch'];del model;gc.collect();torch.cuda.empty_cache()
        for current,stats,ids,val,budget in [(tag,inner,part['train'],validation,None),
                (f'{a.task}_fold{a.fold}_{tagkind}_refit',full,part['outer'],None,best)]:
            if current!=tag:
                model,receipt=RUN.fit_model(ref,patient,part,stats,ids,val,kind,current,20261124+a.fold,args,budget)
                del model;gc.collect();torch.cuda.empty_cache()
            folder=work/'models'/current;target=root/'models'/current
            receipt=json.loads((folder/'training.json').read_text())
            # Update only artifact paths; model identity and all scientific values are unchanged.
            for key in ['weights','history']:
                receipt[key]['path']=str(target/Path(receipt[key]['path']).name)
            write_json(folder/'training.json',receipt)
            accepted=publish(folder,target)
            if not accepted:
                for key in ['weights','history']:receipt[key]['path']=str(folder/Path(receipt[key]['path']).name)
                write_json(folder/'training.json',receipt)
            publications.append(dict(model=current,published=accepted,directory=str(target if accepted else folder),
                                     receipt=stamp((target if accepted else folder)/'training.json')))
            print('Published' if accepted else 'Main runner already claimed',current,flush=True)
    write_json(work/'completed.json',dict(completed_at=now(),CPU_threads=args.threads,
        elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,
        peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        peak_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3 if args.device.startswith('cuda') else 0,
        publications=publications,main_model_identity_unchanged=True))

if __name__=='__main__':main()
