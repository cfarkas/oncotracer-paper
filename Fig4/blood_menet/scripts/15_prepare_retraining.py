#!/usr/bin/env python3
"""Admit verified adult HSC and healthy monocyte references into a new experiment."""
import argparse, collections, concurrent.futures, gzip, shutil
import numpy as np
import pandas as pd
import pysam
from pyliftover import LiftOver
from retraining_common import *


def selected_sources():
    with catalog() as connection:
        rows = [dict(r) for r in connection.execute("SELECT * FROM files WHERE accession IN ('GSE104405','GSE206842') AND status='downloaded'")]
    hsc = [r for r in rows if r['accession']=='GSE104405' and r['destination'].endswith('_myCpG.txt.gz')]
    matrix = [r for r in rows if r['accession']=='GSE206842' and r['destination'].endswith('_processed_data.txt.gz')]
    mono = {r['sample']: r for r in rows if r['accession']=='GSE206842' and r['title'].startswith('HD Monocytes ')}
    if len(hsc)!=12 or len(matrix)!=1 or len(mono)!=3: raise ValueError('Audited reference bundle is incomplete')
    for row in hsc:
        ann=json.loads(row['annotations']); fields=characteristics(ann)
        if fields.get('cell type')!='HSCe (CD34+, CD38-,Lineage-)' or 'hg19' not in ' '.join(ann.get('data_processing',[])) or not row['title'].endswith('_mC'):
            raise ValueError('Unexpected HSC phenotype, assembly, or assay')
    for row in mono.values():
        fields=characteristics(json.loads(row['annotations']))
        if fields.get('disease state')!='healthy donor' or fields.get('cell type')!='monocytes isolated from peripheral blood by MACS':
            raise ValueError('Only uncultured healthy sorted monocytes are admitted')
    return sorted(hsc,key=lambda r:r['sample']), matrix[0], sorted(mono.values(),key=lambda r:r['sample'])


def base_record(row,broad,fine,kind,source):
    return dict(id=row['sample'],study=row['accession'],kind=kind,source=source['destination'],sha256=source['sha256'],
        matrix_row=-1,broad=broad,fine=fine,donor=row['title'],group=row['accession']+':whole_study',
        donor_status='Reported donor/sample labels; entire study is one validation block',fold=2 if row['accession']=='GSE104405' else 0,
        label_evidence=row['annotations'],purity='Sorted population; no exact cell-fraction truth',source_sample=row['title'],
        units='Observed regional beta; no invented per-CpG reference values',role='train',origin='verified_collection_20261123',source_profiles=1)


def map_anchor(lift,fasta,chrom,base_one,sequences):
    """methylKit base is one-based; accept a unique hg38 CpG dyad only."""
    matches=lift.convert_coordinate(chrom,int(base_one)-1)
    if len(matches or [])!=1: return None
    target,pos,strand,_=matches[0]
    if target!=chrom or target not in CHROMS: return None
    if target not in sequences: sequences[target]=fasta.fetch(target).upper()
    seq=sequences[target]; pos=int(pos)
    anchor=pos if seq[pos:pos+2]=='CG' else pos-1 if pos>0 and seq[pos-1:pos+1]=='CG' else -1
    if anchor<0 or anchor//1000!=(anchor+1)//1000: return None
    return target,anchor


def prepare_hsc(row):
    out=BASE/'cache'/(row['sample']+'.npz'); rec=out.with_suffix('.json')
    chain=ROOT/'inputs/references/hg19ToHg38.over.chain.gz'
    identity=dict(source_sha256=row['sha256'],chain=stamp(chain),script=sha(__file__),features=stamp(FROZEN/'inputs/candidate_regions.tsv'))
    if rec.exists() and out.exists():
        old=json.loads(rec.read_text())
        if old['inputs']==identity: verify(old['output']); return str(rec)
    if sha(row['destination'])!=row['sha256']: raise ValueError('Source hash mismatch: '+row['sample'])
    regions=read_tsv(FROZEN/'inputs/candidate_regions.tsv')
    lookup={(r['chrom'],int(r['start'])//1000):i for i,r in enumerate(regions)}
    sums=np.zeros(len(regions),np.float64); observations=np.zeros(len(regions),np.int64)
    lift=LiftOver(str(chain)); sequences={}; dyads={}; qc=collections.Counter()
    with pysam.FastaFile(str(REFERENCE)) as fasta:
        for frame in pd.read_csv(row['destination'],sep='\t',chunksize=100000):
            if list(frame.columns)!=['chrBase','chr','base','strand','coverage','freqC','freqT']: raise ValueError('Unexpected methylKit schema')
            for chrom,pos,cov,beta in zip(frame['chr'],frame['base'],frame['coverage'],frame['freqC']):
                if chrom not in CHROMS or not np.isfinite(beta) or cov<5:
                    qc['insufficient_or_non_autosomal']+=1; continue
                if not 0<=beta<=100: raise ValueError('freqC outside percent scale')
                qc['eligible_rows']+=1
                anchor=map_anchor(lift,fasta,chrom,pos,sequences)
                if anchor is None:
                    qc['nonunique_or_non_CpG_or_boundary']+=1; continue
                qc['confirmed_hg38_CpG']+=1
                index=lookup.get((anchor[0],anchor[1]//1000))
                if index is None: continue
                # Combine both observed strands using reported depth; retain one CpG dyad.
                if anchor in dyads:
                    value=dyads[anchor];value[0]+=float(beta)*float(cov)/100;value[1]+=float(cov)
                    qc['duplicate_dyad_combined']+=1
                else:dyads[anchor]=[float(beta)*float(cov)/100,float(cov),index]
                qc['accepted_source_rows']+=1
    for weighted_beta,depth,index in dyads.values():
        sums[index]+=weighted_beta/depth;observations[index]+=1
    qc['accepted_CpGs']=len(dyads)
    fraction=qc['confirmed_hg38_CpG']/max(1,qc['eligible_rows'])
    if fraction<.90 or np.count_nonzero(observations)<10000: raise ValueError('HSC coordinate/coverage audit failed: '+str(dict(qc)))
    beta=np.divide(sums,observations,out=np.full(len(regions),np.nan),where=observations>0).astype(np.float32)
    np.savez_compressed(out,beta=beta,observations=observations.astype(np.float32))
    write_json(rec,dict(inputs=identity,output=stamp(out),qc=dict(qc),confirmed_fraction=fraction,
        coordinate='hg19 one-based base to unique reference-confirmed hg38 CpG; full-dyad bin containment',
        dyad_aggregation='Depth-weighted reported strand betas; one observation per dyad, then equal dyad weight per region. Rounded percentages are not represented as exact read counts.'))
    print('Prepared HSC',row['sample'],int(np.count_nonzero(observations)),'regions',flush=True)
    return str(rec)


def prepare_monocytes(source,rows):
    out=BASE/'cache/GSE206842_monocytes.npz'; receipt=out.with_suffix('.json'); probe_file=FROZEN/'cache/probe_coordinates.npz'
    identity=dict(source_sha256=source['sha256'],probes=stamp(probe_file),script=sha(__file__),samples=[r['sample'] for r in rows])
    if receipt.exists() and out.exists():
        old=json.loads(receipt.read_text())
        if old['inputs']==identity: verify(old['output']); return receipt
    if sha(source['destination'])!=source['sha256']: raise ValueError('Monocyte source hash mismatch')
    coordinates=load_npz(probe_file); mapping=dict(zip(coordinates['probe'].tolist(),coordinates['feature'].tolist()))
    count=len(read_tsv(FROZEN/'inputs/candidate_regions.tsv')); sums=np.zeros((len(rows),count),np.float64); n=np.zeros_like(sums,dtype=np.int32)
    with gzip.open(source['destination'],'rt') as handle:
        for skip,line in enumerate(handle):
            if line.startswith('ID\t'): break
        else: raise ValueError('Missing processed array header')
    columns=[r['title']+suffix for r in rows for suffix in [' b',' p']]
    for chunk in pd.read_csv(source['destination'],sep='\t',skiprows=skip,usecols=['ID',*columns],chunksize=20000):
        indices=chunk['ID'].map(mapping); keep=indices.notna(); ii=indices[keep].to_numpy(int)
        for i,row in enumerate(rows):
            b=pd.to_numeric(chunk.loc[keep,row['title']+' b'],errors='coerce').to_numpy()
            p=pd.to_numeric(chunk.loc[keep,row['title']+' p'],errors='coerce').to_numpy()
            valid=np.isfinite(b)&(b>=0)&(b<=1)&np.isfinite(p)&(p<.05)
            np.add.at(sums[i],ii[valid],b[valid]); np.add.at(n[i],ii[valid],1)
    if np.any((n>0).sum(1)<10000): raise ValueError('Insufficient observed monocyte markers')
    beta=np.divide(sums,n,out=np.full(sums.shape,np.nan),where=n>0).astype(np.float32)
    np.savez_compressed(out,beta=beta,observations=n.astype(np.float32),ids=np.array([r['sample'] for r in rows]))
    write_json(receipt,dict(inputs=identity,output=stamp(out),detection_p_threshold=.05,retained_regions=(n>0).sum(1).tolist()))
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--workers',type=int,default=4); args=parser.parse_args()
    if args.workers<1: parser.error('workers must be positive')
    initialize(); status('auditing_additional_references'); original=verify_original()
    hsc,matrix,mono=selected_sources()
    new_records=[base_record(r,'Progenitor','HSC/MPP','adult_HSC_ERRBS',r) for r in hsc]
    new_records += [base_record(r,'Monocyte','Monocyte','sorted_monocyte_EPIC',matrix) for r in mono]
    write_tsv(BASE/'inputs/additional_reference_manifest.tsv',new_records)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool: receipts=list(pool.map(prepare_hsc,hsc))
    receipts.append(str(prepare_monocytes(matrix,mono)))
    frozen=load_npz(FROZEN/'inputs/references.npz'); beta=[]; observations=[]
    for row in hsc:
        z=load_npz(BASE/'cache'/(row['sample']+'.npz')); beta.append(z['beta']); observations.append(z['observations'])
    z=load_npz(BASE/'cache/GSE206842_monocytes.npz'); beta.extend(z['beta']); observations.extend(z['observations'])
    out={k:v.copy() for k,v in frozen.items()}
    out['beta']=np.concatenate([frozen['beta'],np.stack(beta)]); out['observations']=np.concatenate([frozen['observations'],np.stack(observations)])
    for key in ['id','broad','fine','study','group','fold','role','kind']:
        out[key]=np.concatenate([frozen[key],np.array([r[key] for r in new_records])])
    if not np.array_equal(out['beta'][:len(frozen['beta'])],frozen['beta'],equal_nan=True): raise AssertionError('Frozen reference values changed')
    records=read_tsv(FROZEN/'inputs/reference_profiles.tsv')+new_records
    fields=sorted(set().union(*(r.keys() for r in records))); write_tsv(BASE/'inputs/reference_profiles.tsv',records,fields)
    np.savez_compressed(BASE/'inputs/references.npz',**out)
    for filename in ['patients.npz','candidate_regions.tsv']: shutil.copy2(FROZEN/'inputs'/filename,BASE/'inputs'/filename)
    shutil.copy2(FROZEN/'source_data/marker_coverage_expansion.tsv',BASE/'source_data/marker_coverage_expansion.tsv')
    counts=collections.Counter((r['study'],r['role']) for r in records)
    write_tsv(BASE/'source_data/reference_admission.tsv',[dict(study=s,role=r,profiles=n) for (s,r),n in sorted(counts.items())])
    write_json(BASE/'provenance/references.json',dict(status='complete',completed_at=now(),script=stamp(__file__),
        common=stamp(Path(__file__).with_name('retraining_common.py')),frozen_inputs=original,new_profile_receipts=[stamp(p) for p in receipts],
        new_profiles=len(new_records),new_training_studies=['GSE104405','GSE206842'],training_profiles=int((out['role']=='train').sum()),
        outputs=[stamp(BASE/'inputs'/p) for p in ['references.npz','reference_profiles.tsv','patients.npz']],
        patient_caller_changed=False,reference_values_imputed=False,external_test_and_AML_challenge_unchanged=True))
    status('references_ready',training_profiles=int((out['role']=='train').sum()),new_profiles=len(new_records))

if __name__=='__main__': main()
