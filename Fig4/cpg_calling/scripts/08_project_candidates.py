#!/usr/bin/env python3
"""Isolated native Nanomix/MEnet projections of completed full caller candidates.

Original reference files, caches, fitted fractions and figures are read-only.
Only the full native feature scenario is inferred: no adaptation, new training,
resampling, gating, voting or promotion. Fractions are exploratory projections.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

PAPER=Path(__file__).resolve().parents[3]
CALLING=PAPER/'Fig4/cpg_calling'
FIG4=PAPER/'Fig4'
SUPP=PAPER/'Supp3'
LABEL='dorado_sup52_cpg_v2'
OUT=CALLING/'projections'/LABEL
sys.path.insert(0,str(CALLING/'scripts'))
from run_rockfish import file_info,utc_now


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def link_file(source,destination):
    source=Path(source).resolve();destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if not destination.is_symlink() or destination.resolve()!=source:
            raise RuntimeError('Unexpected existing reference link: '+str(destination))
    else:destination.symlink_to(source,target_is_directory=source.is_dir())


def verify_receipt(value,cache=None):
    cache={} if cache is None else cache
    if isinstance(value,dict):
        if 'path' in value and any(k in value for k in ['sha256','bytes','mtime_ns']):
            path=Path(value['path']).resolve();key=(str(path),'sha256' in value)
            if key not in cache:cache[key]=file_info(path,'sha256' in value)
            for k in ['sha256','bytes','mtime_ns']:
                if k in value and cache[key][k]!=value[k]:raise AssertionError(('Changed receipt input/output',str(path),k))
        for nested in value.values():verify_receipt(nested,cache)
    elif isinstance(value,list):
        for nested in value:verify_receipt(nested,cache)
    return cache


def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    native=OUT/'nanomix';menet=OUT/'menet'
    for root in [native,menet]:
        for directory in ['inputs','cache','logs','source_data','provenance','scripts']:(root/directory).mkdir(parents=True,exist_ok=True)
    for filename in ['atlas_manifest.json','blood6.tsv','pan39.tsv','brain_tian.tsv','brain_lee.tsv','blood.bed','CNS.bed','unresolved.bed']:
        source=FIG4/'inputs'/filename
        if source.exists():link_file(source,native/'inputs'/filename)
    for filename in ['comparison_policy.json','menet_regions.tsv','menet_feature_order.txt','menet_model_manifest.json','menet_imputation.npz','extract_regions.bed']:
        link_file(SUPP/'inputs'/filename,menet/'inputs'/filename)
    for filename in ['support.py','menet_model.py']:
        link_file(SUPP/'scripts'/filename,menet/'scripts'/filename)
    link_file(SUPP/'raw_data/MEnet',menet/'raw_data/MEnet')
    common=load_module('common',FIG4/'scripts/common.py');common.ROOT=native
    extractor=load_module('candidate_nanomix_extractor',FIG4/'scripts/02_extract.py')
    fit=load_module('candidate_nanomix_model',FIG4/'scripts/model.py')
    support=load_module('support',SUPP/'scripts/support.py');support.ROOT=menet;support.FIG4=native
    m_extract=load_module('candidate_menet_extractor',SUPP/'scripts/01_extract.py')
    m_model=load_module('candidate_menet_model',SUPP/'scripts/menet_model.py')
    sources=[Path(__file__),CALLING/'scripts/run_rockfish.py',FIG4/'scripts/common.py',FIG4/'scripts/02_extract.py',
             FIG4/'scripts/model.py',SUPP/'scripts/support.py',SUPP/'scripts/01_extract.py',SUPP/'scripts/menet_model.py',
             SUPP/'raw_data/MEnet/source/MEnet/models.py',Path(sys.modules['nanomix.models'].__file__)]
    references=[p.resolve() for p in (native/'inputs').iterdir() if p.is_file()]
    references += [p.resolve() for p in (menet/'inputs').iterdir() if p.is_file()]
    references += [SUPP/'raw_data/MEnet/1927.pickle',FIG4/'inputs/policy.json']
    preserved=[FIG4/'source_data/library_inventory.tsv',FIG4/'source_data/fractions_all_models.tsv',FIG4/'source_data/model_qc.tsv',
               SUPP/'source_data/menet_minor_fractions.tsv',SUPP/'source_data/menet_coverage.tsv',SUPP/'source_data/menet_null_predictions.npz']
    identities=[file_info(path) for path in dict.fromkeys(sources+references+preserved)]
    manifest=dict(scripts=[file_info(p) for p in sources],locked_inputs=identities,
                  packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','pysam','torch','nanomix']},
                  overrides={'common.ROOT':str(native),'support.ROOT':str(menet),'support.FIG4':str(native),
                             'MEnet_device':'cpu','MEnet_scenarios':['full_native_threshold_80'],
                             'resampling':'not run; native full projection only','Nanomix_error_rate':0.},
                  raw_references_read_only=True,original_outputs_modified=False,training=False,adaptation=False,gating=False,voting=False,promotion=False)
    lock=OUT/'analysis_identity.json'
    if lock.exists() and json.loads(lock.read_text())!=manifest:raise RuntimeError('Projection inputs/code changed; preserve prior outputs and use an explicit new analysis version')
    if not lock.exists():write_json(lock,manifest)
    print('Loading frozen MEnet ensemble on CPU',flush=True)
    model=m_model.Ensemble(device='cpu')
    if model.features!=(SUPP/'inputs/menet_feature_order.txt').read_text().splitlines():raise AssertionError('MEnet feature-order mismatch')
    null,_=model.predict(np.full((1,len(model.features)),np.nan,dtype=np.float32))
    old_null=np.load(SUPP/'source_data/menet_null_predictions.npz')['mean']
    null_delta=float(np.max(abs(null-old_null)))
    if null_delta>1e-5:raise AssertionError('Published ensemble null replay mismatch')
    write_json(OUT/'model_replay.json',dict(null_max_absolute_difference=null_delta,tolerance=1e-5,device='cpu',labels=model.labels))
    return common,extractor,fit,support,m_extract,model,identities,null[0]


def compare_sample(sample,context):
    common,extractor,fit,support,m_extract,model,locked,null=context
    sid=sample['sample'];folder=CALLING/'full'/LABEL/sid;completed=folder/'completed.json'
    receipt=json.loads(completed.read_text())
    assert receipt['status']=='completed_candidate_not_promoted' and receipt['sample']==sid
    assert receipt['molecule_identity_subset_verified'] and receipt['originals_modified'] is False
    verified=verify_receipt(receipt)
    bam=folder/(sid+'.candidate.mod.sorted.bam')
    assert str(bam.resolve()) in {entry['path'] for entry in receipt['outputs']}
    original_bam=Path(sample['bam'])
    assert original_bam.resolve()==Path(receipt['inputs']['original_bam']['path']).resolve()
    record=OUT/'samples'/sid;record.mkdir(parents=True,exist_ok=True)
    baseline=[FIG4/'cache'/sid/'fits.json',SUPP/'cache'/sid/'molecule_CpG_counts.npz',
              SUPP/'cache'/sid/'feature_scenarios.npz',SUPP/'cache'/sid/'menet_predictions.npz']
    baseline += [FIG4/'cache'/sid/f'{name}.npz' for name in common.models_for(sample)]
    identities=[file_info(completed),file_info(bam),file_info(str(bam)+'.bai'),file_info(OUT/'analysis_identity.json')]+[file_info(p) for p in baseline]
    final=record/'completed.json'
    if final.exists():
        prior=json.loads(final.read_text())
        if prior['inputs']!=identities:raise RuntimeError('Changed completed projection inputs: '+sid)
        verify_receipt(prior['outputs']);print(sid,'isolated projections verified and reused',flush=True);return prior
    candidate=dict(sample,bam=str(bam),bam_bytes=str(bam.stat().st_size),bam_mtime_ns=str(bam.stat().st_mtime_ns))
    print(sid,'native candidate extraction',flush=True)
    native_receipt=extractor.extract(candidate)
    original_fractions=pd.read_csv(FIG4/'source_data/fractions_all_models.tsv',sep='\t')
    original_fractions=original_fractions[original_fractions['sample']==sid]
    fractions=[];coverage=[];fits={};parities=[];summaries=[]
    for name in common.models_for(sample):
        markers,cells,A=common.atlas(name)
        z=np.load(common.ROOT/'cache'/sid/f'{name}.npz');m,n=fit.aggregate(z,len(markers))
        old=np.load(FIG4/'cache'/sid/f'{name}.npz');om,on=fit.aggregate(old,len(markers))
        current=fit.fit_counts(A,m,n);original=fit.fit_counts(A,om,on)
        original_rows=original_fractions[original_fractions.atlas==name].set_index('cell_type')
        if original is not None:
            old_delta=max(abs(float(original['fractions'][i])-float(original_rows.loc[cell,'fraction'])) for i,cell in enumerate(cells))
            if old_delta>1e-8:raise AssertionError(('Original Nanomix replay mismatch',sid,name,old_delta))
        else:old_delta=None
        metrics={}
        for arm,zz,nn in [('original',old,on),('candidate',z,n)]:
            count_reads=len(np.unique(zz['read_idx'][zz['n80']>0]));count_markers=int((nn>0).sum());count_calls=int(nn.sum())
            enough=count_reads>=common.POLICY['min_reads'] and count_markers>=common.POLICY['min_markers'] and count_calls>=common.POLICY['min_calls']
            metrics[arm]=dict(informative_reads=count_reads,covered_markers=count_markers,confident_CpG_calls=count_calls,technical_minimum_met=enough)
            coverage.append(dict(sample=sid,domain=sample['domain'],method='Nanomix_LLSE',atlas=name,arm=arm,total_features=len(markers),observed_feature_fraction=count_markers/len(markers),**metrics[arm]))
        if current is not None:
            parity=fit.native_parity(A,m,n,current['fractions']);parities.append(dict(atlas=name,**parity))
            for i,cell in enumerate(cells):
                before=None if original is None else float(original['fractions'][i]);after=float(current['fractions'][i])
                fractions.append(dict(sample=sid,domain=sample['domain'],method='Nanomix_LLSE',atlas=name,primary_atlas=name==common.primary(sample),cell_type=cell,
                                      original_fraction=before,candidate_fraction=after,change_percentage_points=None if before is None else 100*(after-before),
                                      candidate_technical_minimum_met=metrics['candidate']['technical_minimum_met'],candidate_identifiable=current['contrast_rank']==current['required_rank']))
        fits[name]=dict(original_replay=fit.serializable(original),candidate=fit.serializable(current),original_max_abs_replay_difference=old_delta)
        summaries.append(dict(sample=sid,domain=sample['domain'],method='Nanomix_LLSE',atlas=name,original_observed_features=metrics['original']['covered_markers'],
                              candidate_observed_features=metrics['candidate']['covered_markers'],original_confident_calls=int(on.sum()),candidate_confident_calls=int(n.sum()),
                              shared_observed_features=int(((on>0)&(n>0)).sum()),gained_observed_features=int(((on==0)&(n>0)).sum()),lost_observed_features=int(((on>0)&(n==0)).sum()),
                              total_variation=None if original is None or current is None else float(np.abs(original['fractions']-current['fractions']).sum()/2),
                              largest_fraction_change_pp=None if original is None or current is None else float(np.max(np.abs(original['fractions']-current['fractions']))*100)))
    features=support.read_tsv(SUPP/'inputs/menet_regions.tsv');pan=support.read_tsv(FIG4/'inputs/pan39.tsv')
    m_extract.extract(candidate,features,pan,SUPP/'inputs/extract_regions.bed')
    z=np.load(support.ROOT/'cache'/sid/'molecule_CpG_counts.npz');old=np.load(SUPP/'cache'/sid/'molecule_CpG_counts.npz')
    x,meta=support.feature_vector(z,len(features));ox,ometa=support.feature_vector(old,len(features))
    x=x.astype(np.float32);ox=ox.astype(np.float32)
    original_x=np.load(SUPP/'cache'/sid/'feature_scenarios.npz')['X'][0]
    if not np.array_equal(ox,original_x,equal_nan=True):raise AssertionError('Original MEnet feature replay mismatch: '+sid)
    original_predictions=np.load(SUPP/'cache'/sid/'menet_predictions.npz')['mean'][0]
    predictions,folds=model.predict(np.stack([ox,x]))
    delta=float(np.max(np.abs(predictions[0]-original_predictions)))
    if delta>1e-5:raise AssertionError(('Original MEnet inference replay mismatch',sid,delta))
    categories={r['MinorGroup']:r['Tissue'] for _,r in model.categories.iterrows()}
    for i,cell in enumerate(model.labels):
        fractions.append(dict(sample=sid,domain=sample['domain'],method='MEnet',atlas='published_six_model_ensemble',primary_atlas=False,cell_type=cell,major_cell_type=categories[cell],
                              original_fraction=float(original_predictions[i]),candidate_fraction=float(predictions[1,i]),change_percentage_points=float(100*(predictions[1,i]-original_predictions[i])),
                              candidate_fold_min=float(folds[:,1,i].min()),candidate_fold_max=float(folds[:,1,i].max()),
                              scope='Exploratory native normal-reference projection; MEnet does not provide CNS subclasses'))
    coordinates={}
    for arm,zz,metadata,xx in [('original',old,ometa,ox),('candidate',z,meta,x)]:
        _,nn=support.cpg_counts(zz);good=(nn>0)&(zz['cpg_feature']>=0);coordinates[arm]=zz['cpg_coordinate'][good]
        coverage.append(dict(sample=sid,domain=sample['domain'],method='MEnet',atlas='published_six_model_ensemble',arm=arm,
                             total_features=len(features),observed_feature_fraction=float(np.isfinite(xx).mean()),informative_reads=len(support.informative_reads(zz)),**metadata))
    shared_cpg=len(np.intersect1d(coordinates['original'],coordinates['candidate'],assume_unique=True))
    summaries.append(dict(sample=sid,domain=sample['domain'],method='MEnet',atlas='published_six_model_ensemble',
                          original_observed_features=ometa['covered_regions'],candidate_observed_features=meta['covered_regions'],
                          original_confident_calls=ometa['confident_CpG_calls'],candidate_confident_calls=meta['confident_CpG_calls'],
                          shared_observed_features=int((np.isfinite(ox)&np.isfinite(x)).sum()),gained_observed_features=int((~np.isfinite(ox)&np.isfinite(x)).sum()),
                          lost_observed_features=int((np.isfinite(ox)&~np.isfinite(x)).sum()),original_observed_CpGs=len(coordinates['original']),candidate_observed_CpGs=len(coordinates['candidate']),
                          shared_observed_CpGs=shared_cpg,gained_observed_CpGs=len(coordinates['candidate'])-shared_cpg,lost_observed_CpGs=len(coordinates['original'])-shared_cpg,
                          total_variation=float(np.abs(original_predictions-predictions[1]).sum()/2),largest_fraction_change_pp=float(np.max(np.abs(original_predictions-predictions[1]))*100),
                          original_TV_from_missing_only=float(np.abs(original_predictions-null).sum()/2),candidate_TV_from_missing_only=float(np.abs(predictions[1]-null).sum()/2)))
    outputs=[]
    for filename,rows in [('fractions_comparison.tsv',fractions),('coverage_comparison.tsv',coverage),('projection_comparison.tsv',summaries)]:
        path=record/filename;pd.DataFrame(rows).to_csv(path,sep='\t',index=False);outputs.append(file_info(path))
    path=record/'menet_native.npz'
    np.savez_compressed(path,X_candidate=x,X_original=ox,candidate_mean=predictions[1],candidate_folds=folds[:,1],original_replay_mean=predictions[0],labels=np.asarray(model.labels))
    outputs.append(file_info(path));path=record/'nanomix_fits.json';write_json(path,fits);outputs.append(file_info(path))
    for native_folder in [common.ROOT/'cache'/sid,support.ROOT/'cache'/sid]:
        outputs += [file_info(p) for p in native_folder.iterdir() if p.is_file()]
    verify_receipt(locked)
    result=dict(status='complete_exploratory_native_projections_not_promoted',sample=sid,domain=sample['domain'],completed_utc=utc_now(),
                inputs=identities,outputs=outputs,source_receipt_identities_verified=len(verified),nanomix_native_parities=parities,
                MEnet_original_replay_max_absolute_difference=delta,original_outputs_modified=False,training=False,adaptation=False,gating=False,voting=False,promotion=False,
                native_feature_scope='Exact established marker extraction and mean observed per-CpG regional beta; MEnet missing features filled only by published fold statistics',
                limitations=['No matched composition truth; fraction changes do not establish improved cell-type accuracy.',
                             'Full candidate changes HAC to SUP and its modification model; original HAC modification-model version is unknown.',
                             'MEnet fold range is model variation, not a new calibrated confidence interval.',
                             'No candidate bootstrap or predefined fine-composition display gate has been re-evaluated.',
                             'Feature-specific counts differ in scope from the independently computed whole-autosomal CpG counts.'])
    write_json(final,result)
    print(sid,'isolated projections complete',json.dumps(summaries),flush=True)
    return result


def consolidate(samples):
    records=[];pending=[]
    for sid in samples:
        path=OUT/'samples'/sid/'completed.json'
        if path.exists():
            value=json.loads(path.read_text());verify_receipt(value['outputs']);records.append(value)
        else:pending.append(sid)
    outputs=[]
    for stem in ['fractions_comparison','coverage_comparison','projection_comparison']:
        if records:
            result=pd.concat([pd.read_csv(OUT/'samples'/r['sample']/(stem+'.tsv'),sep='\t') for r in records],ignore_index=True)
            path=OUT/(stem+'.tsv');result.to_csv(path,sep='\t',index=False);outputs.append(file_info(path))
    write_json(OUT/'status.json',dict(status='complete' if not pending else 'in_progress',updated_utc=utc_now(),completed_samples=[r['sample'] for r in records],pending_samples=pending,
                                    outputs=outputs,receipts=[file_info(OUT/'samples'/r['sample']/'completed.json') for r in records],promotion=False))
    return pending


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',nargs='+',help='Default: all samples in full_candidate_plan.json')
    parser.add_argument('--watch',action='store_true',help='Process finalized candidates as they become available')
    parser.add_argument('--poll-seconds',type=float,default=30)
    parser.add_argument('--timeout-hours',type=float,default=24)
    args=parser.parse_args()
    if not 1<=args.poll_seconds<=60:parser.error('--poll-seconds must be between 1 and 60')
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
    plan=json.loads((CALLING/'inputs/full_candidate_plan.json').read_text())
    samples=args.samples or plan['samples']
    if not set(samples)<=set(plan['samples']):parser.error('Sample not authorized in the full candidate plan')
    inventory=pd.read_csv(FIG4/'source_data/library_inventory.tsv',sep='\t').set_index('sample',drop=False)
    context=initialize();pending=samples.copy();started=time.monotonic()
    while pending:
        ready=[sid for sid in pending if (CALLING/'full'/LABEL/sid/'completed.json').exists()]
        for sid in ready:
            compare_sample(inventory.loc[sid].to_dict(),context);pending.remove(sid);consolidate(samples)
        if not pending:break
        consolidate(samples)
        if not args.watch:print('Pending full-call receipts:',', '.join(pending),flush=True);break
        if time.monotonic()-started>args.timeout_hours*3600:raise TimeoutError('Full-call candidates still pending: '+', '.join(pending))
        time.sleep(args.poll_seconds)
    verify_receipt(context[-2]);consolidate(samples)


if __name__=='__main__':main()
