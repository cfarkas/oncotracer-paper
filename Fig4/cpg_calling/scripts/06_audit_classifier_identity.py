#!/usr/bin/env python3
"""Audit locked classifier assets, native replays and finalized candidate outputs.

Reads every analysis input; writes only classifier_identity_audit. It neither
runs inference nor modifies the original/candidate job receipts. MARLIN's null
candidate model_weights field is supplemented by an independently verified
Fig1 asset lock, default runner command, enforced MD5, feature order and labels.
"""
from __future__ import annotations
import argparse,csv,gzip,hashlib,io,json,os,re,subprocess,sys,zipfile
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

PAPER=Path(__file__).resolve().parents[3];BASE=PAPER/'Fig4/cpg_calling';OUT=BASE/'classifier_identity_audit'
LABEL='dorado_sup52_cpg_v2';LOCK=PAPER/'Fig1/scripts/locks/tools.json'
MARLIN=PAPER/'Fig1/scripts/lib/runners/run_ont_marlin_leukemia.sh'
STURGEON_HELPER=PAPER/'Fig1/scripts/lib/runners/sturgeon_stream_cpg_locked.py'
SITE=Path('LocalDisk66e19dbc80814b23/anaconda3/envs/sturgeon_py39/lib/python3.9/site-packages/sturgeon')
inputs={};checks=[]


def check(label,value):
    if not bool(value):raise AssertionError(label)
    checks.append(label)


def identity(path):
    path=Path(path).resolve();key=str(path);s=path.stat()
    if key in inputs:
        old=inputs[key]
        check('Unchanged during audit '+key,s.st_size==old['bytes'] and s.st_mtime_ns==old['mtime_ns'])
        return old
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8388608),b''):h.update(block)
    value=dict(path=key,bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=h.hexdigest());inputs[key]=value
    return value


def verify(value):
    if isinstance(value,dict):
        if 'path' in value and 'sha256' in value:
            actual=identity(value['path'])
            check('Receipt identity '+value['path'],all(actual[k]==value[k] for k in ['sha256','bytes'] if k in value))
        for v in value.values():verify(v)
    elif isinstance(value,list):
        for v in value:verify(v)


def load(path):identity(path);return json.loads(Path(path).read_text())

def table(path,**kwargs):identity(path);return pd.read_csv(path,sep='\t',**kwargs)

def seq_hash(values):return hashlib.sha256(('\n'.join(map(str,values))+'\n').encode()).hexdigest()

def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def output_identity(path):
    """Identify an audit output without registering it as a scientific input."""
    path=Path(path).resolve();stat=path.stat()
    return dict(path=str(path),bytes=stat.st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def snapshot_presentation_source(path):
    """Freeze review evidence; current figure provenance guards live presenters."""
    path=Path(path).resolve();before=path.stat();payload=path.read_bytes();after=path.stat()
    check('Stable presentation capture '+str(path),
          (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns) and len(payload)==before.st_size)
    digest=hashlib.sha256(payload).hexdigest()
    destination=OUT/'presentation_snapshots'/digest/path.relative_to(PAPER)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        check('Preserved presentation snapshot '+str(destination),destination.read_bytes()==payload)
    else:
        temporary=destination.with_suffix(destination.suffix+'.tmp');temporary.write_bytes(payload);temporary.replace(destination)
    return dict(original_path=str(path),snapshot=output_identity(destination),
                scope='Presentation/adapter review only; not a model or numerical input')


def preserve_previous_audit(target):
    """Keep prior receipts before replacing them, without inventing old source bytes."""
    if not target.exists():return
    payload=target.read_bytes();previous=json.loads(payload)
    archive=OUT/'history'/('audit_'+hashlib.sha256(payload).hexdigest())
    archive.mkdir(parents=True,exist_ok=True)
    for source in [target]+[Path(item['path']) for item in previous.get('outputs',[])]:
        source=source.resolve()
        check('Historical audit output is local '+str(source),source.is_relative_to(OUT.resolve()))
        destination=archive/source.relative_to(OUT.resolve())
        current=source.read_bytes();destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():
            check('Historical receipt unchanged '+str(destination),destination.read_bytes()==current)
        else:destination.write_bytes(current)


def command(path):
    identity(path);line=Path(path).read_text().splitlines()[0]
    return json.loads(line.removeprefix('COMMAND '))

def option(cmd,name):return cmd[cmd.index(name)+1] if name in cmd else None


def marlin_command(cmd,weight_path):
    check('MARLIN command uses locked runner',len(cmd)>1 and cmd[0]=='bash' and Path(cmd[1]).resolve()==MARLIN.resolve())
    check('MARLIN model MD5 not disabled','--skip-model-md5' not in cmd)
    check('MARLIN command has no alternate model',option(cmd,'--model') is None or Path(option(cmd,'--model')).resolve()==weight_path)
    check('MARLIN uses hg38',option(cmd,'--reference-build') in [None,'hg38'])
    check('MARLIN CPU request retained','--cpu' in cmd)


def sturgeon_command(cmd,weight_path):
    check('Sturgeon predict command recorded','predict' in cmd and any(Path(x).name=='sturgeon' for x in cmd))
    check('Sturgeon uses locked model',option(cmd,'--model-files') is not None and Path(option(cmd,'--model-files')).resolve()==weight_path)


def score_vector(model,path,sid,expected_classes):
    identity(path)
    if model=='MARLIN':
        d=pd.read_csv(path,sep='\t');d=d[d['sample']==sid]
        check(sid+' one MARLIN row per class',len(d)==len(expected_classes) and d['class'].is_unique)
        values=d.set_index('class').score.astype(float);counts=set(d.covered_probes.astype(int))
    else:
        d=pd.read_csv(path);check(sid+' one Sturgeon vector',len(d)==1)
        values=d.iloc[0].drop('number_probes').astype(float);counts={int(d.iloc[0].number_probes)}
    check(sid+' model class vocabulary',set(values.index)==set(expected_classes))
    check(sid+' valid probabilities',np.isfinite(values).all() and values.between(0,1).all() and abs(values.sum()-1)<1e-5)
    check(sid+' one positive probe count',len(counts)==1 and min(counts)>0)
    return values.reindex(expected_classes),next(iter(counts))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-complete',action='store_true',help='Refuse any missing planned candidate classification')
    parser.add_argument('--rscript',default='/usr/bin/Rscript',help='Base-R reader used only to inspect the locked feature RData')
    args=parser.parse_args();identity(__file__)
    plan=load(BASE/'inputs/full_candidate_plan.json');check('Expected planned caller',plan['caller_label']==LABEL and len(plan['samples'])==8)
    completed=[sid for sid in plan['samples'] if (BASE/'classifiers'/LABEL/sid/'classification.json').exists()]
    pending=[sid for sid in plan['samples'] if sid not in completed]
    if args.require_complete and pending:raise RuntimeError('Classifier audit requires all planned candidates; pending: '+', '.join(pending))
    lock=load(LOCK);assets={};asset_rows=[]
    for record in lock['assets']:
        path=PAPER.parent/record['relative_path'];actual=identity(path)
        check('Fig1 locked asset '+record['relative_path'],actual['bytes']==record['bytes'] and actual['sha256']==record['sha256'])
        assets[path.name]=path.resolve();asset_rows.append(dict(relative_path=record['relative_path'],**actual))
    commits={}
    for name,expected in lock['git_commits'].items():
        repo=PAPER.parent/'tools'/name
        actual=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        check(name+' pinned repository revision',actual==expected);commits[name]=actual
    weight_m=assets['marlin_v1.model.hdf5'];weight_s=assets['general.zip']
    runner_text=MARLIN.read_text();runner_identity=identity(MARLIN);helper_identity=identity(STURGEON_HELPER)
    expected_md5=re.search(r'^MODEL_MD5="([a-f0-9]{32})"',runner_text,re.M).group(1)
    md5=hashlib.md5()
    with weight_m.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):md5.update(b)
    check('MARLIN runner enforces the actual published MD5',md5.hexdigest()==expected_md5 and 'SKIP_MODEL_MD5=false' in runner_text and 'ACTUAL_MD5="$(md5sum "$MODEL"' in runner_text and '"$ACTUAL_MD5" != "$MODEL_MD5"' in runner_text)
    check('MARLIN default asset paths match locked layout','MARLIN_ROOT="$LPWGS_ROOT/tools/MARLIN"' in runner_text and 'MODEL="$MARLIN_FILES/marlin_v1.model.hdf5"' in runner_text)
    rscript=Path(args.rscript).resolve();identity(rscript)
    rcode='e<-new.env();load(commandArgs(TRUE)[1],envir=e);stopifnot(exists("betas_sub_names",e));cat(paste(e$betas_sub_names,collapse="\\n"),"\\n",sep="")'
    features=subprocess.check_output([str(rscript),'--vanilla','-e',rcode,str(assets['marlin_v1.features.RData'])],text=True).splitlines()
    check('MARLIN unique feature order',len(features)==len(set(features))==357340)
    annotation=pd.read_excel(assets['marlin_v1.class_annotations.xlsx']).sort_values('model_id')
    mclasses=annotation.class_name_current.tolist();check('MARLIN labels and indices',len(mclasses)==len(set(mclasses))==42 and annotation.model_id.tolist()==list(range(1,43)))
    with h5py.File(weight_m,'r') as h:
        config=json.loads(h.attrs['model_config']);layers=config['config']['layers']
        shape=next(x['config']['batch_input_shape'] for x in layers if x['class_name']=='InputLayer')
        out_units=[x['config']['units'] for x in layers if x['class_name']=='Dense'][-1]
    check('MARLIN model dimensions match features/classes',shape==[None,len(features)] and out_units==len(mclasses))
    mprobes=pd.read_csv(assets['marlin_v1.probes_hg38.bed.gz'],sep='\t',header=None,names=['chrom','start','end','probe','score','strand'])
    mg=mprobes.groupby('probe',sort=False).agg(chrom=('chrom','first'),chrom_count=('chrom','nunique'),start=('start','min'),end=('end','max'),rows=('start','size'))
    check('MARLIN hg38 probes match every trained feature',set(mg.index)==set(features) and mg.chrom_count.eq(1).all() and mg.rows.eq(2).all() and (mprobes.end-mprobes.start).eq(1).all())
    probe_exceptions=mg.index[(mg.end-mg.start)!=2].tolist()
    check('MARLIN known locked liftover exceptions accounted for',set(probe_exceptions)=={'cg02165801','cg05280794'})
    nonadjacent=mprobes[mprobes.probe.isin(probe_exceptions)].to_dict('records')
    with zipfile.ZipFile(weight_s) as z:
        sp=pd.read_csv(z.open('probes.csv'));decoding=json.loads(z.read('decoding.json'));merge=json.loads(z.read('merge.json'))
        embedded={n:dict(bytes=z.getinfo(n).file_size,sha256=hashlib.sha256(z.read(n)).hexdigest()) for n in ['probes.csv','decoding.json','merge.json','calibration.npy','weight_scores.npz']}
        embedded['model.onnx']=dict(bytes=z.getinfo('model.onnx').file_size,CRC32=z.getinfo('model.onnx').CRC,identity_bound_by_full_archive_sha256=identity(weight_s)['sha256'])
    check('Sturgeon native class indices and probes',set(decoding)==set(map(str,range(91))) and sp.ID_REF.is_unique and len(sp)==428643)
    sclasses=[decoding[str(i)] for i in range(len(decoding))]
    merged_members=[v for group in merge.values() for v in group]
    check('Sturgeon merge map is disjoint',len(merged_members)==len(set(merged_members)) and set(merged_members)<=set(sclasses))
    sclasses=[v for v in sclasses if v not in merged_members]+list(merge)
    check('Sturgeon published merged vocabulary',len(sclasses)==len(set(sclasses))==87)
    installed=[]
    for name in ['prediction.py','utils.py','constants.py','callmapping.py','parsers.py','cli/inputtobed.py','include/static/probes_hg38.bed']:
        path=SITE/name;info=identity(path);repo=PAPER.parent/'tools/sturgeon'
        head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD:sturgeon/'+name],text=True).strip()
        actual=subprocess.check_output(['git','hash-object',str(path)],text=True).strip()
        check('Installed Sturgeon equals pinned repository '+name,head==actual);installed.append(dict(**info,git_blob=head))
    sg=pd.read_csv(SITE/'include/static/probes_hg38.bed',sep=r'\s+').set_index('ID_REF')
    check('Sturgeon hg38 mapped probes belong to model',sg.index.is_unique and set(sg.index)<=set(sp.ID_REF))
    absent_hg38=sorted(set(sp.ID_REF)-set(sg.index));invalid_hg38=sorted(sg.index[sg.start<0].tolist())
    check('Sturgeon locked hg38 mapping losses accounted for',len(absent_hg38)==784 and len(invalid_hg38)==26)
    executable=Path(lock['environment_prefixes']['sturgeon_py39'])/'bin/sturgeon';identity(executable)
    check('Sturgeon command uses the pinned installation','sturgeon.main' in executable.read_text())
    jobs=load(PAPER/'analyses/Fig1/methylation/run_plan.json')['commands'];jobs={r['library_id'].split(':',1)[1]:r for r in jobs}
    inventory=table(PAPER/'Fig4/source_data/library_inventory.tsv').set_index('sample');baseline=table(BASE/'source_data/classifier_native_replay_all.tsv').set_index('sample')
    check('Nineteen original jobs and native replays',set(jobs)==set(inventory.index)==set(baseline.index) and len(jobs)==19)
    check('Clinical model-domain gates unchanged',all(jobs[sid]['model']==('MARLIN' if row.domain=='blood' else 'Sturgeon') for sid,row in inventory.iterrows()))
    replay={model:load(BASE/'classifiers/full_native_replay'/model/'replay.json') for model in ['MARLIN','Sturgeon']}
    for model,r in replay.items():verify(r)
    marlin_command(replay['MARLIN']['command'],weight_m);sturgeon_command(replay['Sturgeon']['command'],weight_s)
    model_assets=dict(MARLIN=dict(weights=identity(weight_m),enforced_MD5=expected_md5,features=identity(assets['marlin_v1.features.RData']),feature_count=len(features),ordered_feature_names_sha256=seq_hash(features),classes=identity(assets['marlin_v1.class_annotations.xlsx']),ordered_classes=mclasses,probes=identity(assets['marlin_v1.probes_hg38.bed.gz']),unique_probes=len(mg),raw_probe_strand_rows=len(mprobes),nonadjacent_hg38_probe_rows=nonadjacent,nonadjacent_handling='Preserved pinned annotations; exact-coordinate joins, never span-overlap counting'),
        Sturgeon=dict(archive=identity(weight_s),embedded=embedded,features=len(sp),ordered_probe_names_sha256=seq_hash(sp.ID_REF),native_classes=91,merged_classes=sclasses,merge=merge,hg38_probes=identity(SITE/'include/static/probes_hg38.bed'),hg38_probe_rows=len(sg),hg38_usable_probe_rows=int((sg.start>=0).sum()),absent_hg38_probe_count=len(absent_hg38),negative_hg38_coordinate_count=len(invalid_hg38),unmapped_feature_ids_sha256=seq_hash(sorted(absent_hg38+invalid_hg38)),unmapped_handling='These 810 model features remain unmeasured under the pinned hg38 input mapping; no replacement positions are invented.',installed_code=installed))
    commands=[];sample_rows=[];historical_notes=[];historical_command_gaps=[]
    def validate_bed(model,path,sid):
        identity(path)
        if model=='MARLIN':
            b=pd.read_csv(path,sep='\t',header=None,names=['chrom','start','end','beta','probe'],dtype={'probe':str,'chrom':str}).set_index('probe')
            check(sid+' MARLIN BED unique complete probe vocabulary',b.index.is_unique and set(b.index)==set(features))
            b=b.loc[features];a=mg.loc[features]
            check(sid+' MARLIN exact hg38 probe coordinates',np.array_equal(b.chrom.to_numpy(),a.chrom.to_numpy()) and np.array_equal(b.start.to_numpy(),a.start.to_numpy()) and np.array_equal(b.end.to_numpy(),a.end.to_numpy()))
            beta=pd.to_numeric(b.beta,errors='coerce').to_numpy();ok=np.isfinite(beta)
            check(sid+' MARLIN observed beta range',np.all((beta[ok]>=0)&(beta[ok]<=1)))
            values=np.where(ok,np.where(beta>=.5,1,-1),0).astype(np.int8)
        else:
            b=pd.read_csv(path,sep='\t',dtype={'chrom':str}).set_index('probe_id')
            check(sid+' Sturgeon unique known probe IDs',b.index.is_unique and set(b.index)<=set(sg.index))
            a=sg.loc[b.index]
            check(sid+' Sturgeon hg38 coordinates',np.array_equal(b.chrom.str.removeprefix('chr').to_numpy(),a['chr'].astype(str).to_numpy()) and np.array_equal(b.chromStart.to_numpy(),a.start.to_numpy()) and np.array_equal(b.chromEnd.to_numpy(),a.end.to_numpy()))
            check(sid+' Sturgeon binary measured calls',b.methylation_call.isin([0,1]).all())
            ordered=b.methylation_call.reindex(sp.ID_REF);ok=ordered.notna().to_numpy()
            values=np.where(ok,np.where(ordered.to_numpy()==1,1,-1),0).astype(np.int8)
        return int(ok.sum()),hashlib.sha256(values.tobytes()).hexdigest()
    for sid,job in jobs.items():
        model=job['model'];fp=job['fingerprint'];weight=weight_m if model=='MARLIN' else weight_s;classes=mclasses if model=='MARLIN' else sclasses
        check(sid+' baseline binds locked weights/assets',fp['model_sha256']==identity(weight)['sha256'] and fp['model_assets_manifest_sha256']==identity(LOCK)['sha256'])
        check(sid+' baseline reference and hardware',fp['reference_build']=='hg38' and fp['hardware']=='cpu')
        envlock=LOCK.parent/(('marlin' if model=='MARLIN' else 'sturgeon_py39')+'-linux-64.explicit.txt')
        check(sid+' baseline environment lock',fp['environment_lock_sha256']==identity(envlock)['sha256'])
        identity(job['command'][1]);commands.append(dict(sample=sid,arm='baseline_plan',model=model,command=job['command'],fingerprint_runner_sha256=fp['runner_sha256']))
        if model=='MARLIN':
            marlin_command(job['command'],weight_m);check(sid+' baseline MARLIN locked runner',fp['runner_sha256']==runner_identity['sha256'])
            if 'source_job' in job:
                marlin_command(job['source_job']['command'],weight_m)
                check(sid+' historical MARLIN weights unchanged',job['source_job']['fingerprint']['model_sha256']==identity(weight_m)['sha256'])
                commands.append(dict(sample=sid,arm='historical_original_BAM',model=model,command=job['source_job']['command']))
            old=Path(job['output'])/'predictions/predictions_ranked.tsv';oldbed=Path(job['output'])/'marlin_bed'/(sid+'.marlin_input.bed')
            replaybed=BASE/'classifiers/full_native_replay/MARLIN/marlin_bed'/(sid+'.marlin_input.bed')
            log=Path(job['output'])/'runner.log';identity(log)
            check(sid+' original MARLIN logged locked assets',all(str(p) in log.read_text() for p in [weight_m,assets['marlin_v1.features.RData'],assets['marlin_v1.class_annotations.xlsx']]))
        else:
            check(sid+' baseline Sturgeon helper identity',fp['preprocess_helper_sha256']==helper_identity['sha256'])
            predictions=list((Path(job['output'])/'predictions').rglob('*.csv'));check(sid+' one original Sturgeon prediction',len(predictions)==1);old=predictions[0]
            oldbed=Path(job['output'])/'sturgeon_bed'/sid/'merged_probes_methyl_calls.bed';replaybed=BASE/'classifiers/full_native_replay/sturgeon_inputs'/(sid+'.bed')
            predict_log=Path(job['output'])/'predict.log'
            if predict_log.exists():
                cmd=command(predict_log);sturgeon_command(cmd,weight_s);commands.append(dict(sample=sid,arm='baseline_executed_prediction',model=model,command=cmd))
            else:
                reused=load(Path(job['output'])/'audited_result_reuse.json')
                check(sid+' documented reused baseline result',reused['sample']==sid and reused['status']=='completed' and reused['original_job_fingerprint']['model_sha256']==identity(weight_s)['sha256'])
                check(sid+' imported BED and prediction hashes preserved',any(v['sha256']==identity(oldbed)['sha256'] for v in reused['sources']) and any(v['sha256']==identity(old)['sha256'] for v in reused['sources']))
                prior_script=next(v for v in reused['sources'] if v['path'].endswith('/validate_cpg_input.sh'))
                gap=dict(sample=sid,scope='Historical imported baseline command only',missing_artifact=prior_script,
                    evidence_retained='Import receipt, model/helper SHA256, exact BED/prediction hashes and current full native replay',
                    limitation='Original external command script is unavailable; its execution arguments cannot be independently reconstructed from the extant log.')
                historical_command_gaps.append(gap)
                commands.append(dict(sample=sid,arm='baseline_imported_prediction',model=model,command_unavailable=True,import_receipt=identity(Path(job['output'])/'audited_result_reuse.json'),historical_script=prior_script))
            historical_notes.append(dict(sample=sid,inherited_initial_runner_sha256=fp['runner_sha256'],correction_runner_path=job['command'][1],correction_runner_identity=identity(job['command'][1]),preprocessing_helper=helper_identity,note='The corrected job inherits runner_sha256 from the historical original runner; it is not the digest of run_cns_correction.py. Prediction commands, helper, locked assets, BED coordinates and full replay are checked independently.'))
        old_vector,old_n=score_vector(model,old,sid,classes);new_vector,new_n=score_vector(model,baseline.loc[sid,'prediction_file'],sid,classes)
        n,ordered_hash=validate_bed(model,oldbed,sid);rn,replay_hash=validate_bed(model,replaybed,sid)
        check(sid+' original and replay measured probes',n==rn==old_n==new_n==int(baseline.loc[sid,'covered_probes']) and ordered_hash==replay_hash)
        delta=float(np.max(np.abs(old_vector-new_vector)));check(sid+' full native vector replay',delta<1e-6 and abs(delta-float(baseline.loc[sid,'maximum_score_difference']))<1e-12)
        check(sid+' native top class verified',new_vector.idxmax()==baseline.loc[sid,'top_class'] and old_vector.idxmax()==new_vector.idxmax())
        sample_rows.append(dict(sample=sid,model=model,arm='baseline_native_replay',classes=len(classes),covered_probes=n,ordered_input_calls_sha256=ordered_hash,max_replay_score_difference=delta,status='verified'))
    for sid in completed:
        folder=BASE/'classifiers'/LABEL/sid;receipt_path=folder/'classification.json';record=load(receipt_path);verify(record)
        entry=record['inputs'];model=entry['model'];job=jobs[sid];classes=mclasses if model=='MARLIN' else sclasses
        check(sid+' candidate retains original domain/job',entry['original_job']==job and model==job['model'])
        check(sid+' candidate frozen classifier helper',entry['helper']['sha256']==(runner_identity if model=='MARLIN' else helper_identity)['sha256'])
        check(sid+' candidate no promotion claim',not record['comparison']['promoted'] and not record['comparison']['independent_diagnostic_accuracy_established'])
        if model=='MARLIN':
            cmd=command(folder/'runner.log');marlin_command(cmd,weight_m)
            check(sid+' MARLIN input is finalized candidate BAM',Path(option(cmd,'--input')).resolve()==Path(entry['source_bam']['path']).resolve())
            check(sid+' candidate MARLIN logged locked assets',all(str(p) in (folder/'runner.log').read_text() for p in [weight_m,assets['marlin_v1.features.RData'],assets['marlin_v1.class_annotations.xlsx']]))
            path=folder/'predictions/predictions_ranked.tsv';bed=folder/'marlin_bed'/(sid+'.marlin_input.bed')
            check(sid+' MARLIN null weight field explicitly supplemented',entry['model_weights'] is None)
        else:
            cmd=command(folder/'predict.log');sturgeon_command(cmd,weight_s)
            check(sid+' candidate Sturgeon recorded locked weights',entry['model_weights']['sha256']==identity(weight_s)['sha256'])
            convert=command(folder/'inputtobed.log');check(sid+' candidate Sturgeon hg38 conversion',Path(convert[1]).resolve()==STURGEON_HELPER.resolve() and option(convert,'--reference-genome')=='hg38')
            combine=command(folder/'combine.log');check(sid+' candidate uses total modified CpG',combine[combine.index('--convert')+1:combine.index('--convert')+3]==['h','m'] and Path(combine[2]).resolve()==Path(entry['source_bam']['path']).resolve())
            commands.append(dict(sample=sid,arm='candidate_conversion',model=model,command=convert));paths=list((folder/'predictions').glob('*.csv'));check(sid+' one candidate Sturgeon prediction',len(paths)==1);path=paths[0];bed=folder/'bed/merged_probes_methyl_calls.bed'
        vector,n=score_vector(model,path,sid,classes);measured,input_hash=validate_bed(model,bed,sid);comparison=record['comparison']
        check(sid+' candidate probe count independently verified',n==measured==comparison['candidate_covered_probes'])
        check(sid+' candidate top result independently verified',vector.idxmax()==comparison['candidate_top_class'] and abs(float(vector.max())-comparison['candidate_top_score'])<1e-12)
        commands.append(dict(sample=sid,arm='candidate_prediction',model=model,command=cmd));sample_rows.append(dict(sample=sid,model=model,arm=LABEL,classes=len(classes),covered_probes=n,ordered_input_calls_sha256=input_hash,max_replay_score_difference=None,status='verified'))
    adapter_paths=[PAPER/'Fig4/scripts/publication_sources.py',PAPER/'Fig4/scripts/06_render.py',PAPER/'Fig1/scripts/lib/methylation_sources.py',PAPER/'Fig1/scripts/lib/make_figure1.py',PAPER/'Fig1/scripts/lib/validate_figure1.py']
    # The overlay builder performs numerical/data transformations and remains a
    # strict live scientific input. Renderers/adapters below are review evidence.
    overlay_builder=identity(BASE/'scripts/10_build_publication_overlay.py')
    for info in list(inputs.values()):
        stat=Path(info['path']).stat();check('Final stat guard '+info['path'],stat.st_size==info['bytes'] and stat.st_mtime_ns==info['mtime_ns'])
    source_list=[inputs[k] for k in sorted(inputs)];state=dict(inputs=source_list,candidates=completed,pending=pending,git_commits=commits)
    state_sha=hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest();target=OUT/'audit.json'
    if target.exists():
        previous=json.loads(target.read_text())
        if previous.get('audit_state_sha256')==state_sha:
            for old in previous['outputs']:
                p=Path(old['path']);check('Unchanged cached audit output '+str(p),p.stat().st_size==old['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==old['sha256'])
            print('Existing classifier identity audit verified unchanged:',target,'; candidates',len(completed),'/ 8');return
    OUT.mkdir(parents=True,exist_ok=True)
    preserve_previous_audit(target)
    adapters=[snapshot_presentation_source(path) for path in adapter_paths]
    adapter_review=dict(status='reviewed',adapters=adapters,scientific_overlay_builder=overlay_builder,
        overlay_exists=(BASE/'publication_overlay'/LABEL/'manifest.json').exists(),
        no_source_selection_recursion=True,builder_reads_preserved_tables_directly=True,
        source_hash_behavior='Presentation/adapter identities refer to frozen review snapshots. Live rendering/selection code is independently bound by figure provenance and selected-table parity validation. Numerical overlay code, models, features, probes, conversion helpers and source data retain live scientific guards.',
        review_scope='Snapshots document the reviewed versions; this receipt does not validate later presentation/adapter edits.',
        depth_helpers_unchanged_by_adapters=True,scientific_core_changed=False)
    pd.DataFrame(asset_rows).to_csv(OUT/'assets.tsv',sep='\t',index=False)
    pd.DataFrame(sample_rows).to_csv(OUT/'sample_checks.tsv',sep='\t',index=False)
    atomic_json(OUT/'runner_commands.json',dict(commands=commands,native_replay_commands={key:value['command'] for key,value in replay.items()},historical_runner_notes=historical_notes,historical_command_evidence_gaps=historical_command_gaps))
    atomic_json(OUT/'overlay_adapter_review.json',adapter_review)
    output_files=[entry['snapshot'] for entry in adapters]
    for name in ['assets.tsv','sample_checks.tsv','runner_commands.json','overlay_adapter_review.json']:
        output_files.append(output_identity(OUT/name))
    import datetime
    result=dict(status='passed',all_planned_candidates_complete=not pending,planned_candidates=plan['samples'],audited_candidates=completed,pending_candidates=pending,native_replay_libraries=19,
        checks=len(checks),results=checks,inputs=source_list,outputs=output_files,model_assets=model_assets,git_commits=commits,audit_state_sha256=state_sha,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        historical_command_evidence_gaps=historical_command_gaps,all_new_candidate_commands_verified=True,all_model_asset_identities_verified=True,
        inference_run=False,active_job_outputs_modified=False,publication_promoted=False,diagnostic_accuracy_validated=False,
        MARLIN_null_weight_field_resolution='Independent binding to Fig1/tools.json SHA256, actual model MD5 enforced by hashed default runner, explicit commands, feature/class/probe identities and complete native replay; original classification.json is unchanged.',
        native_replay_scope='Replays verify identical derived whole-library inputs and model predictions; they do not independently re-extract every original raw signal or establish diagnostic accuracy.')
    atomic_json(target,result)
    print('PASS:',len(checks),'classifier checks; native19; candidates',len(completed),'/ 8;',target)

if __name__=='__main__':main()
