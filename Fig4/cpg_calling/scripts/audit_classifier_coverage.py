#!/usr/bin/env python3
"""Explain existing whole-CpG versus classifier-feature coverage, without inference.

Reads finalized receipts, probe BEDs, saved modkit extracts/pileups and original
BAM parent tags. Writes a separate audit only; never changes a producer/output.
"""
from __future__ import annotations
import argparse,hashlib,json,re,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pysam

PAPER=Path(__file__).resolve().parents[3]
BASE=PAPER/'Fig4/cpg_calling';LABEL='dorado_sup52_cpg_v2'
STURGEON_PROBES=Path('LocalDisk66e19dbc80814b23/anaconda3/envs/sturgeon_py39/lib/python3.9/site-packages/sturgeon/include/static/probes_hg38.bed')
INPUTS={};CHECKS=[]

def check(name,value):
    if not bool(value):raise AssertionError(name)
    CHECKS.append(name)

def identity(path):
    path=Path(path).resolve();key=str(path);stat=path.stat()
    if key in INPUTS:
        check('Stable input '+key,stat.st_size==INPUTS[key]['bytes'] and stat.st_mtime_ns==INPUTS[key]['mtime_ns'])
        return INPUTS[key]
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8388608),b''):digest.update(block)
    value=dict(path=key,bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=digest.hexdigest());INPUTS[key]=value
    return value

def load(path):identity(path);return json.loads(Path(path).read_text())
def frame(path,**kwargs):identity(path);return pd.read_csv(path,sep='\t',**kwargs)
def save_json(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def verify_files(files):
    for item in files:
        actual=identity(item['path'])
        check('Receipt hash '+item['path'],all(actual[k]==item[k] for k in ['bytes','sha256'] if k in item))

def child_parent_map(bam,missing):
    identity(bam);mapping={};observed_missing=set();primary=0;child=0
    with pysam.AlignmentFile(bam) as handle:
        header=handle.header.to_dict()
        for read in handle:
            if read.is_secondary or read.is_supplementary:continue
            primary+=1;parent=read.get_tag('pi') if read.has_tag('pi') else read.query_name
            if parent in missing:observed_missing.add(parent)
            if read.has_tag('pi'):mapping[read.query_name]=parent;child+=1
    check('Every missing requested parent represented in original BAM',observed_missing==missing)
    return mapping,dict(primary_records=primary,split_child_records=child,missing_parents_observed=len(observed_missing),program_records=header.get('PG',[]))

def stream_sturgeon(path,probes,missing,child_map):
    identity(path);count=np.zeros((len(probes),12),dtype=np.int64);totals=dict(extracted_rows=0,eligible_C_rows=0,query_CpG_rows=0,missing_parent_rows=0,nonneutral_rows=0)
    blocks={str(chrom):(group.index.to_numpy(),group.start.to_numpy()) for chrom,group in probes.groupby('chr',sort=False)}
    columns=['read_id','chrom','ref_position','mod_qual','mod_code','canonical_base','modified_primary_base','query_kmer','base_qual']
    for chunk in pd.read_csv(path,sep='\t',usecols=columns,chunksize=250000):
        totals['extracted_rows']+=len(chunk)
        chunk=chunk[(chunk.mod_code=='m')&(chunk.canonical_base=='C')&(chunk.modified_primary_base=='C')&(chunk.ref_position!=-1)].copy()
        chunk['query_CpG']=chunk.query_kmer.str[2:4].str.upper().eq('CG')
        if missing:
            parents=chunk.read_id.map(child_map).fillna(chunk.read_id)
            chunk['retained_parent']=~parents.isin(missing)
        else:chunk['retained_parent']=True
        totals['eligible_C_rows']+=len(chunk);totals['query_CpG_rows']+=int(chunk.query_CpG.sum())
        totals['missing_parent_rows']+=int((~chunk.retained_parent).sum())
        totals['nonneutral_rows']+=int(((chunk.mod_qual>.7)|(chunk.mod_qual<.3)).sum())
        for chrom,part in chunk.groupby('chrom',sort=False):
            key=str(chrom).removeprefix('chr')
            if key not in blocks:continue
            ix,starts=blocks[key];positions=part.ref_position.to_numpy();p=part.mod_qual.to_numpy()
            masks=[np.ones(len(part),dtype=bool),part.query_CpG.to_numpy(),part.retained_parent.to_numpy(),part.base_qual.to_numpy()>=20]
            for k,keep in enumerate(masks):
                for j,state in enumerate([np.ones(len(part),dtype=bool),p>.7,p<.3]):
                    selected=np.sort(positions[keep&state])
                    count[ix,k*3+j]+=np.searchsorted(selected,starts+26,side='right')-np.searchsorted(selected,starts-25,side='left')
    return count,totals

def sturgeon_state(count,k=0):
    raw,positive,negative=count[:,k*3:k*3+3].T
    return np.where(positive>negative,1,np.where(negative>positive,-1,0))

def compare_probe_states(sid,model,a,b):
    old=a!=0;new=b!=0;shared=old&new
    return dict(sample=sid,model=model,original_measured=int(old.sum()),candidate_measured=int(new.sum()),
        shared_measured=int(shared.sum()),gained_measured=int((~old&new).sum()),lost_measured=int((old&~new).sum()),
        shared_same_binary_state=int((shared&(a==b)).sum()),shared_changed_binary_state=int((shared&(a!=b)).sum()))

def marlin_pileup(path,annotations):
    d=frame(path,header=None)
    lookup=annotations[['chrom','start','probe']].copy();lookup.chrom=lookup.chrom.astype(str).str.removeprefix('chr')
    selected=d[[0,1,9,11,12,13,14,15,16,17]].copy()
    selected.columns=['chrom','start','valid','modified','canonical','other_mod','delete','fail','diff','nocall']
    selected.chrom=selected.chrom.astype(str).str.removeprefix('chr')
    joined=lookup.merge(selected,on=['chrom','start'],how='left',validate='one_to_many')
    columns=['valid','modified','canonical','other_mod','delete','fail','diff','nocall']
    return joined.groupby('probe')[columns].sum().astype(np.int64)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--samples',nargs='+',required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    out=args.out.resolve();check('Audit output confined to own namespace',out.is_relative_to((BASE/'classifier_coverage_audit').resolve()));out.mkdir(parents=True,exist_ok=True)
    identity(__file__);plan=load(BASE/'inputs/full_candidate_plan.json');check('Only planned unique libraries',set(args.samples)<=set(plan['samples']) and len(set(args.samples))==len(args.samples))
    jobs={job['library_id'].split(':',1)[1]:job for job in load(PAPER/'analyses/Fig1/methylation/run_plan.json')['commands']}
    for path in [BASE/'scripts/04_count_full_cpg.py',BASE/'scripts/06_classify_candidate.py',BASE/'scripts/03_recall_full_libraries.py',PAPER/'Fig1/scripts/lib/runners/sturgeon_stream_cpg_locked.py',PAPER/'Fig1/scripts/lib/runners/run_ont_marlin_leukemia.sh',PAPER/'Fig1/scripts/locks/tools.json']:identity(path)
    lock=load(PAPER/'Fig1/scripts/locks/tools.json');archive=PAPER.parent/'resources/sturgeon_models/general.zip'
    expected=next(x for x in lock['assets'] if x['relative_path'].endswith('general.zip'))
    # Read only the model probe vocabulary; full archive validation belongs to the model audit.
    with zipfile.ZipFile(archive) as z:model_probe_ids=pd.read_csv(z.open('probes.csv')).ID_REF.tolist()
    probes=pd.read_csv(identity(STURGEON_PROBES)['path'],sep=r'\s+',dtype={'chr':str})
    probes=probes[(probes.start>=0)&probes.ID_REF.isin(model_probe_ids)].sort_values(['chr','start']).reset_index(drop=True)
    check('Pinned Sturgeon denominator',len(model_probe_ids)==428643 and len(probes)==427833)
    summaries=[];losses=[];probe_changes=[];extract_rows=[];marlin_rows=[];details={}
    for sid in args.samples:
        print(sid,'auditing saved features',flush=True)
        folder=BASE/'full'/LABEL/sid;dest=BASE/'classifiers'/LABEL/sid
        completed=load(folder/'completed.json');classifier=load(dest/'classification.json');comparison=classifier['comparison']
        check(sid+' finalized candidate',completed['status']=='completed_candidate_not_promoted' and classifier['inputs']['source_bam']['path'].endswith(sid+'.candidate.mod.sorted.bam'))
        verify_files(classifier['outputs']);verify_files([classifier['inputs']['call_receipt']])
        counts={arm:load(folder/'full_cpg_counts'/arm/'counting.json')['summary'] for arm in ['original','candidate']}
        changes=load(folder/'full_cpg_counts/comparison.json')
        missing_path=folder/'requested_molecules_not_emitted.txt';identity(missing_path);missing=set(missing_path.read_text().splitlines())-{''}
        check(sid+' missing-parent denominator',len(missing)==completed['requested_molecules_not_emitted'])
        identity(folder/'dorado.log');filtered=re.findall(r'Simplex reads filtered:\s*(\d+)',(folder/'dorado.log').read_text());filtered=int(filtered[-1]) if filtered else None
        row=dict(sample=sid,model=comparison['model'],**{k:completed[k] for k in ['original_primary_records','original_split_child_records','requested_raw_molecules','emitted_primary_records','requested_molecules_not_emitted']},
            not_emitted_percent=100*len(missing)/completed['requested_raw_molecules'],dorado_logged_filtered_reads=filtered,
            not_emitted_minus_logged_filter_count=len(missing)-filtered if filtered is not None else None,
            original_confident_autosomal_CpGs=changes['original_confident_CpGs'],candidate_confident_autosomal_CpGs=changes['candidate_confident_CpGs'],autosomal_CpG_change_percent=changes['percent_change'],
            original_classifier_probes=comparison['original_covered_probes'],candidate_classifier_probes=comparison['candidate_covered_probes'],classifier_probe_change_percent=comparison['probe_change_percent'],
            original_top_class=comparison['original_top_class'],candidate_top_class=comparison['candidate_top_class'],original_top_score=comparison['original_top_score'],candidate_top_score=comparison['candidate_top_score'])
        for arm in ['original','candidate']:
            for key in ['qualified_reads','qualified_read_CpG_calls','confident_read_CpG_calls','distinct_qualified_CpGs']:row[arm+'_'+key]=counts[arm][key]
            row[arm+'_read_CpG_confident_retention_percent']=100*counts[arm]['confident_read_CpG_calls']/counts[arm]['qualified_read_CpG_calls']
        model=comparison['model'];old=Path(jobs[sid]['output']);oldbam=Path(completed['inputs']['original_bam']['path'])
        if model=='Sturgeon':
            child_map,bam_info=child_parent_map(oldbam,missing);details[sid]=dict(original_BAM_parent_audit=bam_info)
            check(sid+' original primary/split counts',bam_info['primary_records']==completed['original_primary_records'] and bam_info['split_child_records']==completed['original_split_child_records'])
            oldextract=old/'modkit_extract'/sid/(sid+'.modkit_extract.txt')
            if not oldextract.exists():
                reuse=load(old/'audited_result_reuse.json');oldextract=Path(next(v['path'] for v in reuse['sources'] if v['path'].endswith('.modkit_extract.txt')))
            extracts=dict(original=oldextract,candidate=dest/'extract'/(sid+'.modkit_extract.txt'))
            matrices={};states={}
            for arm,path in extracts.items():
                matrix,totals=stream_sturgeon(path,probes,missing if arm=='original' else set(),child_map if arm=='original' else {})
                matrices[arm]=matrix;states[arm]=sturgeon_state(matrix)
                bed=old/'sturgeon_bed'/sid/'merged_probes_methyl_calls.bed' if arm=='original' else dest/'bed/merged_probes_methyl_calls.bed'
                saved=frame(bed).set_index('probe_id');expected_states=np.where(saved.methylation_call.reindex(probes.ID_REF).to_numpy()==1,1,np.where(saved.methylation_call.reindex(probes.ID_REF).to_numpy()==0,-1,0))
                check(sid+' '+arm+' exact saved Sturgeon feature replay',np.array_equal(states[arm],expected_states))
                check(sid+' '+arm+' saved classifier count',int((states[arm]!=0).sum())==comparison[arm+'_covered_probes'])
                np.savez_compressed(out/(sid+'_'+arm+'_sturgeon_probe_counts.npz'),probe_ids=probes.ID_REF.to_numpy(dtype=str),counts=matrix)
                extract_rows.append(dict(sample=sid,arm=arm,**totals,non_query_CpG_rows=totals['eligible_C_rows']-totals['query_CpG_rows'],
                    measured_probes=int((states[arm]!=0).sum()),measured_with_query_CpG_only=int((sturgeon_state(matrix,1)!=0).sum()),
                    measured_after_excluding_not_emitted_parents=int((sturgeon_state(matrix,2)!=0).sum()),measured_with_baseQ20_only=int((sturgeon_state(matrix,3)!=0).sum()),
                    raw_evidence_probe_windows=int((matrix[:,0]>0).sum()),neutral_only_probe_windows=int(((matrix[:,0]>0)&(matrix[:,1]+matrix[:,2]==0)).sum()),
                    tied_nonneutral_probe_windows=int(((matrix[:,1]==matrix[:,2])&(matrix[:,1]>0)).sum())))
            a,b=states['original'],states['candidate'];ca,cb=matrices['original'],matrices['candidate'];lost=(a!=0)&(b==0)
            entry=compare_probe_states(sid,model,a,b);entry.update(
                lost_candidate_no_eligible_rows=int((lost&(cb[:,0]==0)).sum()),
                lost_candidate_only_neutral_rows=int((lost&(cb[:,0]>0)&(cb[:,1]+cb[:,2]==0)).sum()),
                lost_candidate_nonneutral_tie=int((lost&(cb[:,1]+cb[:,2]>0)&(cb[:,1]==cb[:,2])).sum()),
                lost_original_support_only_nonquery_CpG=int((lost&(ca[:,4]+ca[:,5]==0)).sum()),
                lost_original_becomes_unmeasured_with_query_CpG_only=int((lost&(sturgeon_state(ca,1)==0)).sum()),
                lost_original_support_only_not_emitted_parents=int((lost&(ca[:,7]+ca[:,8]==0)).sum()),
                lost_original_becomes_unmeasured_without_not_emitted_parents=int((lost&(sturgeon_state(ca,2)==0)).sum()),
                lost_original_support_only_baseQ_below20=int((lost&(ca[:,10]+ca[:,11]==0)).sum()),
                lost_candidate_no_rows_and_original_only_nonquery_CpG=int((lost&(cb[:,0]==0)&(ca[:,4]+ca[:,5]==0)).sum()))
            check(sid+' lost-probe decomposition sums',sum(entry[k] for k in ['lost_candidate_no_eligible_rows','lost_candidate_only_neutral_rows','lost_candidate_nonneutral_tie'])==entry['lost_measured'])
            losses.append(entry);row.update(entry);row['model_feature_denominator']=428643;row['usable_hg38_feature_denominator']=427833
            for i in np.flatnonzero((a==0)!=(b==0)):
                probe_changes.append(dict(sample=sid,model=model,probe_id=probes.iloc[i].ID_REF,chrom=probes.iloc[i]['chr'],position=int(probes.iloc[i].start),original_state=int(a[i]),candidate_state=int(b[i]),
                    original_eligible_rows=int(ca[i,0]),candidate_eligible_rows=int(cb[i,0]),original_query_CpG_nonneutral=int(ca[i,4]+ca[i,5]),
                    original_retained_parent_nonneutral=int(ca[i,7]+ca[i,8]),candidate_positive=int(cb[i,1]),candidate_negative=int(cb[i,2])))
        else:
            oldbed=frame(old/'marlin_bed'/(sid+'.marlin_input.bed'),header=None,names=['chrom','start','end','beta','probe'])
            newbed=frame(dest/'marlin_bed'/(sid+'.marlin_input.bed'),header=None,names=['chrom','start','end','beta','probe']).set_index('probe').loc[oldbed.probe].reset_index()
            check(sid+' MARLIN trained feature denominator',len(oldbed)==357340 and oldbed.probe.is_unique)
            a=np.where(oldbed.beta.notna(),np.where(oldbed.beta>=.5,1,-1),0);b=np.where(newbed.beta.notna(),np.where(newbed.beta>=.5,1,-1),0)
            check(sid+' MARLIN saved feature counts',int((a!=0).sum())==comparison['original_covered_probes'] and int((b!=0).sum())==comparison['candidate_covered_probes'])
            oldcompleted=load(old/'completed.json');oldpileup=Path(oldcompleted['fingerprint']['source_pileup']['path']);verify_files([oldcompleted['fingerprint']['source_pileup']])
            annotations=frame(dest/'resources/marlin_v1.probes_hg38.bed',header=None,names=['chrom','start','end','probe','score','strand'])
            arrays={}
            for arm,path in [('original',oldpileup),('candidate',dest/'pileup'/(sid+'.modkit_marlin_probes.pileup'))]:
                counts_by_probe=marlin_pileup(path,annotations).loc[oldbed.probe];arrays[arm]=counts_by_probe
                check(sid+' '+arm+' MARLIN pileup feature count',int((counts_by_probe.valid>0).sum())==comparison[arm+'_covered_probes'])
                log=path.parent.parent/'logs'/(path.name+'.motif_CG0_reference.stderr.log');identity(log);text=log.read_text()
                threshold=re.search(r'setting threshold ([0-9.]+).*base C, percentile (\d+), (\d+) total',text)
                check(sid+' '+arm+' logged MARLIN threshold',threshold is not None)
                totals={key:int(counts_by_probe[key].sum()) for key in counts_by_probe.columns}
                marlin_rows.append(dict(sample=sid,arm=arm,confidence_threshold=float(threshold[1]),threshold_percentile=int(threshold[2]),threshold_sample_probabilities=int(threshold[3]),**totals))
            oldcounts,newcounts=arrays['original'],arrays['candidate'];lost=(a!=0)&(b==0)
            entry=compare_probe_states(sid,model,a,b);entry.update(
                lost_with_candidate_filtered_calls=int((lost&(newcounts.fail.to_numpy()>0)).sum()),
                lost_with_candidate_no_modification_calls=int((lost&(newcounts.nocall.to_numpy()>0)).sum()),
                lost_with_candidate_mismatch_or_deletion=int((lost&((newcounts['diff']+newcounts.delete).to_numpy()>0)).sum()),
                lost_with_no_candidate_pileup_evidence=int((lost&(newcounts.sum(axis=1).to_numpy()==0)).sum()))
            losses.append(entry);row.update(entry);row['model_feature_denominator']=357340;row['usable_hg38_feature_denominator']=357340
            for i in np.flatnonzero((a==0)!=(b==0)):
                probe_changes.append(dict(sample=sid,model=model,probe_id=oldbed.iloc[i].probe,chrom=oldbed.iloc[i].chrom,position=int(oldbed.iloc[i].start),original_state=int(a[i]),candidate_state=int(b[i]),
                    original_valid=int(oldcounts.iloc[i].valid),candidate_valid=int(newcounts.iloc[i].valid),candidate_fail=int(newcounts.iloc[i].fail),candidate_nocall=int(newcounts.iloc[i].nocall)))
            details[sid]=dict(molecule_loss_attribution='Existing MARLIN pileups lack read IDs; per-probe attribution to missing parents is unavailable without additional extraction.',duplicate_collapse=completed.get('recovery',{}).get('duplicates_removed',0))
        summaries.append(row)
    for name,rows in [('summary',summaries),('loss_decomposition',losses),('sturgeon_extract_counts',extract_rows),('marlin_pileup_counts',marlin_rows)]:
        pd.DataFrame(rows).to_csv(out/(name+'.tsv'),sep='\t',index=False)
    pd.DataFrame(probe_changes).to_csv(out/'probe_changes.tsv.gz',sep='\t',index=False,compression='gzip')
    for item in INPUTS.values():
        stat=Path(item['path']).stat();check('Final source stat '+item['path'],stat.st_size==item['bytes'] and stat.st_mtime_ns==item['mtime_ns'])
    report=dict(status='passed',samples=args.samples,caller_label=LABEL,scope='Descriptive audit of completed cases only; no scientific result or figure selection changed',checks=len(CHECKS),results=CHECKS,
        inputs=list(INPUTS.values()),details=details,script=INPUTS[str(Path(__file__).resolve())],
        no_raw_calling=True,no_model_inference=True,original_outputs_modified=False,diagnostic_accuracy_established=False,
        caveats=['Context and missing-parent counterfactual contributions overlap and are not additive causal decompositions.',
                 'Sturgeon evidence windows use existing locked inclusive [start-25,start+26] bounds and strict p>0.7 or p<0.3; ties are unmeasured.',
                 'MARLIN default sampled filtering is not the whole-autosome fixed confidence>=0.8 endpoint.',
                 'Original all-context versus candidate CpG-only models, HAC versus SUP sequences, alignment and disabled new read splitting change multiple processing components.',
                 'Not-emitted requested parent IDs include unavailable input signals and filtered reads; differences from the aggregate filter log are not assigned individual causes.',
                 'Model features include non-autosomal probes; the whole-CpG endpoint covers chr1-22 only.'],
        model_probe_archive=dict(path=str(archive.resolve()),recorded_Fig1_sha256=expected['sha256'],full_archive_rehash_performed_in_this_audit=False),
        count_matrix_columns=['all_rows','all_positive','all_negative','query_CpG_rows','query_CpG_positive','query_CpG_negative','retained_parent_rows','retained_parent_positive','retained_parent_negative','baseQ20_rows','baseQ20_positive','baseQ20_negative'])
    report['outputs']=[dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(out.iterdir()) if path.is_file() and path.name!='audit.json']
    save_json(out/'audit.json',report)
    print(pd.DataFrame(summaries)[['sample','original_confident_autosomal_CpGs','candidate_confident_autosomal_CpGs','original_classifier_probes','candidate_classifier_probes','gained_measured','lost_measured']].to_string(index=False),flush=True)
    print('PASS',len(CHECKS),'checks;',out,flush=True)

if __name__=='__main__':main()
