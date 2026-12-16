#!/usr/bin/env python3
"""Prepare a deduplicated, previously unused broad-lineage validation cohort.

GSE166844 and GSE103541 are the same publication family; use only GSE166844.
The five purified populations support broad labels, not naive/memory/Treg truth.
The cohort contains monozygotic twins; profiles are not independent donors.
"""
import csv,gzip,hashlib,json,re,sqlite3,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from refined_common import ROOT,stamp,sha,write_json,write_tsv,load_npz,now

OUT=ROOT/'blood_menet/hybrid_20261124/new_normal_holdout'
EXP=ROOT/'reference_expansion_20261123'
SOURCE=ROOT/'blood_menet/retrained_20261123'
STUDIES=['GSE167998','GSE186458','GSE206842','GSE104405','GSE87196','GSE63409','GSE49667']
LABELS={'B-cells':'B cell','CD4 T-cells':'CD4 T cell','CD8 T-cells':'CD8 T cell','Monocytes':'Monocyte','Granulocytes':'Granulocyte'}
PMID='33739972'

def read_soft(path):
    records={};series={};current=None
    with gzip.open(path,'rt') as f:
        for line in f:
            line=line.rstrip('\n')
            if line.startswith('^SAMPLE = '):
                current=line.split(' = ',1)[1];records[current]={}
            elif line.startswith('!Series_') and ' = ' in line:
                k,v=line.split(' = ',1);series.setdefault(k[8:],[]).append(v)
            elif current and line.startswith('!Sample_') and ' = ' in line:
                k,v=line.split(' = ',1);records[current].setdefault(k[8:],[]).append(v)
    return series,records


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'prepared.json').exists():raise SystemExit('Prepared holdout is immutable.')
    db=sqlite3.connect('file:'+str(EXP/'normal_blood/collection.sqlite')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    row=db.execute("SELECT * FROM files WHERE accession='GSE166844' AND status='downloaded'").fetchone()
    if row is None:raise ValueError('Verified GSE166844 matrix is not available')
    raw=Path(row['destination']);raw_stamp=stamp(raw)
    if raw_stamp['sha256']!=row['sha256']:raise ValueError('Source checksum differs from the download catalog')
    series,samples=read_soft(EXP/'metadata/GSE166844_family.soft.gz')
    old_series,old_samples=read_soft(EXP/'metadata/GSE103541_family.soft.gz')
    if series.get('pubmed_id')!=[PMID] or old_series.get('pubmed_id')!=[PMID]:raise ValueError('Publication family changed')
    with gzip.open(raw,'rt') as f:header=next(csv.reader(f))
    actual_columns=set(header)
    ids=[]
    for gsm,record in samples.items():
        source=record.get('source_name_ch1',[''])[0]
        if source not in LABELS:continue
        descriptions=record.get('description',[])
        chip=[x for x in descriptions if re.fullmatch(r'\d+_R\d\dC\d\d',x)]
        characteristics=dict(x.split(': ',1) for x in record.get('characteristics_ch1',[]) if ': ' in x)
        if len(chip)!=1 or 'patientid' not in characteristics:raise ValueError('Unresolved sample mapping: '+gsm)
        col=chip[0]
        if col not in actual_columns or col+'_Detection_Pval' not in actual_columns:raise ValueError('Missing matrix sample: '+gsm)
        ids.append(dict(sample=gsm,array_id=col,donor=characteristics['patientid'],broad=LABELS[source],
                        publication_family='PMID:'+PMID,role='heldout_only',fine_label_available=False))
    if len(ids)!=141 or len(set(r['array_id'] for r in ids))!=141:raise ValueError('Unexpected retained reference set')
    old_row=db.execute("SELECT * FROM files WHERE accession='GSE103541' AND status='downloaded'").fetchone()
    with gzip.open(old_row['destination'],'rt') as f:old_header=next(csv.reader(f))[1:]
    shared=set(old_header)&actual_columns
    if len(shared)!=136:raise ValueError('Unexpected overlap with older publication-family matrix')
    all_current_chips=set(r['array_id'] for r in ids);all_gsm=set(r['sample'] for r in ids)
    audit=[]
    for study in STUDIES:
        s,r=read_soft(ROOT/'blood_menet/metadata'/f'{study}_family.soft.gz')
        all_text=json.dumps(r)
        chips=set(re.findall(r'\b\d+_R\d\dC\d\d\b',all_text))
        overlap=sorted(chips&all_current_chips)
        if PMID in s.get('pubmed_id',[]) or overlap or set(r)&all_gsm:raise ValueError('Overlap with fitting study: '+study)
        audit.append(dict(study=study,pubmed_ids=s.get('pubmed_id',[]),shared_array_ids=overlap,shared_GSM_ids=sorted(set(r)&all_gsm)))
    unique=np.unique(np.concatenate([load_npz(SOURCE/'models'/f'{task}_coverage_flat_fold-1_seed20261222/features.npz')['ix'] for task in ['broad','fine']]))
    probes=load_npz(ROOT/'blood_menet/refined_20261121/cache/probe_coordinates.npz')
    mapping=pd.DataFrame({k:probes[k] for k in ['probe','feature','chrom','anchor']})
    mapping=mapping[mapping.feature.isin(unique)].sort_values('probe').drop_duplicates(['chrom','anchor'])
    lookup={int(v):i for i,v in enumerate(unique)}
    probe_index=dict(zip(mapping.probe,mapping.feature.map(lookup)))
    sums=np.zeros((len(ids),len(unique)),float);counts=np.zeros_like(sums,dtype=np.int32)
    names=[r['array_id'] for r in ids];columns=[header[0] or 'Unnamed: 0',*[x for name in names for x in [name,name+'_Detection_Pval']]]
    total=matched=0;start=time.monotonic()
    for chunk in pd.read_csv(raw,usecols=columns,chunksize=20000):
        probe=chunk.iloc[:,0].astype(str);locations=probe.map(probe_index);keep=locations.notna();ii=locations[keep].to_numpy(int)
        if len(ii):
            for j,name in enumerate(names):
                beta=pd.to_numeric(chunk.loc[keep,name],errors='coerce').to_numpy(float)
                det=pd.to_numeric(chunk.loc[keep,name+'_Detection_Pval'],errors='coerce').to_numpy(float)
                valid=np.isfinite(beta)&(beta>=0)&(beta<=1)&np.isfinite(det)&(det<.05)
                np.add.at(sums[j],ii[valid],beta[valid]);np.add.at(counts[j],ii[valid],1)
        total+=len(chunk);matched+=len(ii)
        if total%100000==0:print('Processed',total,'probe rows;',matched,'mapped unique-CpG rows',flush=True)
    beta=np.divide(sums,counts,out=np.full(sums.shape,np.nan),where=counts>0).astype(np.float32)
    if min((counts>0).sum(1))<100:raise ValueError('Insufficient heldout overlap')
    output=OUT/'references.npz'
    np.savez_compressed(output,beta=beta,observations=counts,ix=unique,samples=np.array([r['sample'] for r in ids]),
                        donors=np.array([r['donor'] for r in ids]),broad=np.array([r['broad'] for r in ids]))
    write_tsv(OUT/'samples.tsv',ids)
    receipt=dict(prepared_at=now(),study='GSE166844',source=raw_stamp,metadata=stamp(EXP/'metadata/GSE166844_family.soft.gz'),
            probe_coordinates=stamp(ROOT/'blood_menet/refined_20261121/cache/probe_coordinates.npz'),script=stamp(__file__),
            output=stamp(output),profiles=141,individual_identifiers=len(set(r['donor'] for r in ids)),
            full_publication_cohort='30 individuals from 15 monozygotic twin pairs; 29 individuals have retained blood profiles',
            family_pair_mapping_resolved=False,independent_donor_claim=False,training_overlap_audit=audit,
            related_GEO_series='GSE103541',exact_shared_array_ids=len(shared),deduplication='Only the newer GSE166844 matrix is admitted, as heldout data only',
            source_rows=total,matched_unique_CpGs=matched,regions=len(unique),minimum_observed_regions=int((counts>0).sum(1).min()),
            detection_p_threshold=.05,coordinates='Existing verified hg38 mapping; each CpG counted once; region coordinates identical to training',
            training_used=False,hyperparameter_selection_used=False,fine_subtype_truth_available=False,
            paper='https://journals.plos.org/plosgenetics/article?id=10.1371/journal.pgen.1009443',elapsed_seconds=time.monotonic()-start)
    write_json(OUT/'prepared.json',receipt)
    write_json(EXP/'provenance/publication_family_audit_20261124.json',dict(studies=['GSE103541','GSE166844'],publication_family='PMID:'+PMID,
          exact_shared_array_ids=len(shared),do_not_count_as_independent_studies=True,training_admission_unchanged=True,
          cohort='Monozygotic twin cohort; retain family grouping',evidence=stamp(OUT/'prepared.json')))
    print(json.dumps({k:receipt[k] for k in ['profiles','individual_identifiers','matched_unique_CpGs','regions','minimum_observed_regions']},indent=2))

if __name__=='__main__':main()
