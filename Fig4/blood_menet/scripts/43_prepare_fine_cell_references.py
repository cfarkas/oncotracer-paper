#!/usr/bin/env python3
"""Admit sorted adult GESTALT references, retaining unseen donor checks.

Uses author-normalized EPIC betas, explicit sample-to-array joins, and unique
reference-confirmed hg38 CpGs. Whole blood/PBMCs are not purified references.
Granulocytes have no finer label. A deterministic donor split precedes beta QC.
"""
import argparse, collections, csv, gzip, hashlib, json, re, sqlite3, time
from pathlib import Path
import numpy as np
import pandas as pd
from refined_common import ROOT, load_npz, stamp, sha, write_json, write_tsv, now, verify

SOURCE=ROOT/'blood_menet/retrained_20261123'
EXP=ROOT/'reference_expansion_20261123'
DEFAULT=ROOT/'blood_menet/fine_reference_expansion_20261125'
LABELS={'Naïve B':('B cell','Naive B cell'), 'Naïve CD4':('CD4 T cell','Naive CD4 T cell'),
        'Naïve CD8':('CD8 T cell','Naive CD8 T cell'), 'Monocytes':('Monocyte','Monocyte'),
        'Natural Killer cells':('NK cell','NK cell'), 'Granulocytes':('Granulocyte','')}
STUDIES=['GSE167998','GSE186458','GSE206842','GSE104405','GSE87196','GSE63409','GSE49667',
         'GSE35069','GSE68456','GSE166844','GSE103541']
ARRAY_PATTERN=r'(?<![0-9])[0-9]+_R[0-9]{2}C[0-9]{2}'

def read_metadata(path):
    series={};samples={};current=None
    with gzip.open(path,'rt') as f:
        for line in f:
            line=line.rstrip('\r\n')
            if line.startswith('^'):
                current=None
                if line.startswith('^SAMPLE = '):
                    current=line.split(' = ',1)[1];samples[current]={}
            elif line.startswith('!Series_') and ' = ' in line:
                k,v=line.split(' = ',1);series.setdefault(k[8:],[]).append(v)
            elif current and line.startswith('!Sample_') and ' = ' in line:
                k,v=line.split(' = ',1);samples[current].setdefault(k[8:],[]).append(v)
    return series,samples

def chars(record):
    return {k.lower():v for k,v in (x.split(': ',1) for x in record['characteristics_ch1'] if ': ' in x)}

def selected_manifest(samples,header):
    donors=set();rows=[];excluded=[]
    for gsm,x in samples.items():
        source=x['source_name_ch1'][0]
        if source not in LABELS:
            excluded.append(dict(id=gsm,source=source,reason='Mixed blood/PBMC; no purified subtype truth'));continue
        c=chars(x);donor=c['donor id']
        if int(c['age'])<18 or x.get('organism_ch1')!=['Homo sapiens']:raise ValueError('Not an adult human reference')
        if x.get('platform_id')!=['GPL21145'] or 'noob-BMIQ normalized β' not in x['data_processing']:
            raise ValueError('Unexpected assay or normalization')
        chips=set(re.findall(ARRAY_PATTERN,' '.join(x.get('supplementary_file',[]))))
        if len(chips)!=1:raise ValueError('Ambiguous sample-array identity: '+gsm)
        chip=next(iter(chips))
        if header.count(chip)!=1:raise ValueError('Absent/duplicated array in matrix: '+chip)
        pos=header.index(chip)
        if pos+1>=len(header) or header[pos+1]!='Detection_Pval':raise ValueError('Detection P pairing differs')
        broad,fine=LABELS[source];donors.add(donor)
        rows.append(dict(id=gsm,array_id=chip,beta_column=pos,detection_column=pos+1,title=x['title'][0],
            donor=donor,age=int(c['age']),sex=c['sex'],source=source,study='GSE184269',
            group='GSE184269:'+donor,broad=broad,fine=fine,kind='adult_primary_sorted_EPIC',
            publication_family='GSE184269:PMID34706222+37589453'))
    if len(rows)!=119 or len(donors)!=24 or len(excluded)!=48:raise ValueError('Unexpected cohort structure')
    if len({x['array_id'] for x in rows})!=len(rows):raise ValueError('Duplicated retained array')
    if len({(x['donor'],x['fine'] or x['broad']) for x in rows})!=len(rows):raise ValueError('Unresolved technical replicate')
    held=set(sorted(donors,key=lambda d:hashlib.sha256(('Fig4-fine-reference-20261125:'+d).encode()).hexdigest())[:6])
    for row in rows:
        row['role']='unseen_donor_check' if row['donor'] in held else 'auxiliary_fine_reference'
        row['fold']=-3 if row['donor'] in held else -2
        row['label_scope']='Broad granulocyte only; no neutrophil label inferred' if not row['fine'] else 'Published sorted-cell identity'
    return rows,excluded,sorted(held)

def overlap_audit(series,samples):
    ids=set(samples);chips=set(re.findall(ARRAY_PATTERN,json.dumps(samples)));pub=set(series.get('pubmed_id',[]));audit=[]
    for study in STUDIES:
        choices=[ROOT/'blood_menet/metadata'/f'{study}_family.soft.gz',EXP/'metadata'/f'{study}_family.soft.gz']
        path=next((p for p in choices if p.is_file()),None)
        if path is None:raise ValueError('Missing overlap-audit metadata: '+study)
        old,ss=read_metadata(path)
        shared_id=sorted(ids&set(ss));shared_array=sorted(chips&set(re.findall(ARRAY_PATTERN,json.dumps(ss))))
        shared_pub=sorted(pub&set(old.get('pubmed_id',[])))
        if shared_id or shared_array or shared_pub:raise ValueError('Reference/validation overlap: '+study)
        audit.append(dict(study=study,metadata=stamp(path),shared_GSM=shared_id,shared_array=shared_array,shared_publication=shared_pub))
        print('Audited identity overlap:',study,flush=True)
    return audit

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args();out=args.output.resolve();start=time.monotonic()
    for folder in ['inputs','source_data','provenance','logs']:(out/folder).mkdir(parents=True,exist_ok=True)
    receipt=out/'provenance/fine_reference_preparation.json'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        for item in [*old['inputs'],*old['outputs']]:verify(item)
        print('Verified completed reference preparation',flush=True);return
    db=sqlite3.connect('file:'+str(EXP/'normal_blood/collection.sqlite')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    rr=db.execute("SELECT destination,sha256 FROM files WHERE accession='GSE184269' AND status='downloaded'").fetchall()
    if len(rr)!=1:raise ValueError('Expected exactly one verified author-normalized matrix')
    raw=Path(rr[0]['destination']);raw_stamp=stamp(raw)
    if raw_stamp['sha256']!=rr[0]['sha256']:raise ValueError('Download checksum differs')
    metadata=EXP/'metadata/GSE184269_family.soft.gz';series,samples=read_metadata(metadata)
    if set(series.get('pubmed_id',[]))!={'34706222','37589453'}:raise ValueError('Publication identity changed')
    with gzip.open(raw,'rt') as f:header=next(csv.reader(f,delimiter='\t'))
    if header[0]!='ID_RED':raise ValueError('Unexpected probe header')
    rows,excluded,held=selected_manifest(samples,header)
    write_tsv(out/'inputs/additional_reference_manifest.tsv',rows)
    write_tsv(out/'source_data/excluded_mixed_profiles.tsv',excluded)
    split=dict(created_at=now(),heldout_donors=held,heldout_donor_count=6,fitting_donor_count=18,
        algorithm='First six donor IDs sorted by SHA256(Fig4-fine-reference-20261125:<donor>); fixed before beta values read',
        new_donor_check='Within-study donors; not an independent-study validation of augmented models')
    write_json(out/'provenance/frozen_donor_split.json',split)
    audit=overlap_audit(series,samples)
    base=load_npz(SOURCE/'inputs/references.npz')
    probe=ROOT/'blood_menet/refined_20261121/cache/probe_coordinates.npz';mapping=load_npz(probe)
    if len(set(mapping['probe']))!=len(mapping['probe']):raise ValueError('Nonunique mapped CpG probe')
    lookup=dict(zip(mapping['probe'],mapping['feature']));width=len(base['features'])
    sums=np.zeros((len(rows),width),np.float64);counts=np.zeros_like(sums,dtype=np.int32)
    colnames=['probe' if i==0 else ('det_'+header[i-1] if v=='Detection_Pval' else v) for i,v in enumerate(header)]
    if len(set(colnames))!=len(colnames):raise ValueError('Ambiguous processed matrix columns')
    columns=['probe',*[c for r in rows for c in [r['array_id'],'det_'+r['array_id']]]]
    total=matched=0;seen=set();invalid=np.zeros(len(rows),int);passed=np.zeros(len(rows),int)
    for chunk in pd.read_csv(raw,sep='\t',header=0,names=colnames,usecols=columns,chunksize=20000):
        probes=chunk['probe'].astype(str)
        if probes.duplicated().any() or seen.intersection(probes):raise ValueError('Duplicated source probe')
        seen.update(probes);locations=probes.map(lookup);keep=locations.notna();ii=locations[keep].to_numpy(int)
        for j,row in enumerate(rows):
            b=pd.to_numeric(chunk.loc[keep,row['array_id']],errors='coerce').to_numpy(float)
            p=pd.to_numeric(chunk.loc[keep,'det_'+row['array_id']],errors='coerce').to_numpy(float)
            outside=np.isfinite(b)&((b<0)|(b>1));invalid[j]+=outside.sum()
            good=np.isfinite(b)&~outside&np.isfinite(p)&(p<.01)
            np.add.at(sums[j],ii[good],b[good]);np.add.at(counts[j],ii[good],1);passed[j]+=good.sum()
        total+=len(chunk);matched+=len(ii)
        if total%100000==0:print('Processed',total,'CpGs;',matched,'mapped',flush=True)
    beta=np.divide(sums,counts,out=np.full(sums.shape,np.nan),where=counts>0).astype(np.float32)
    if (counts>0).sum(1).min()<50000 or invalid.max()>100:raise ValueError('Failed mapped coverage/beta QC')
    for j,row in enumerate(rows):
        row.update(observed_unique_CpGs=int(passed[j]),observed_regions=int((counts[j]>0).sum()),invalid_beta_excluded=int(invalid[j]))
    result={k:v.copy() for k,v in base.items()}
    result['beta']=np.concatenate([base['beta'],beta]);result['observations']=np.concatenate([base['observations'],counts.astype(np.float32)])
    for k in ['id','broad','fine','study','group','fold','role','kind']:
        result[k]=np.concatenate([base[k],np.array([r[k] for r in rows])])
    if not np.array_equal(result['beta'][:len(base['beta'])],base['beta'],equal_nan=True):raise AssertionError('Original beta values changed')
    write_tsv(out/'inputs/additional_reference_manifest.tsv',rows)
    np.savez_compressed(out/'inputs/references.npz',**result)
    details=dict(completed_at=now(),inputs=[stamp(__file__),raw_stamp,stamp(metadata),stamp(probe),stamp(SOURCE/'inputs/references.npz')],
        outputs=[stamp(out/'inputs/references.npz'),stamp(out/'inputs/additional_reference_manifest.tsv'),stamp(out/'provenance/frozen_donor_split.json')],
        source_rows=total,mapped_unique_CpG_rows=matched,eligible_profiles=len(rows),
        fine_fitting_profiles=sum(r['role']=='auxiliary_fine_reference' and bool(r['fine']) for r in rows),
        fine_unseen_donor_profiles=sum(r['role']=='unseen_donor_check' and bool(r['fine']) for r in rows),
        counts_by_fine_role={str(k):v for k,v in collections.Counter((r['fine'],r['role']) for r in rows).items()},
        overlap_audit=audit,patient_calls_changed=False,patient_diagnoses_used=False,reference_missingness_imputed=False,
        aggregation='Observed author-normalized unique-CpG betas averaged per original hg38 1kb region; detection P<0.01. Counts are probes, not read depth.',
        limitations='Same-study unseen donors are distinct from independent-study validation; no malignant or marrow-stage truth added.',
        elapsed_seconds=time.monotonic()-start)
    write_json(receipt,details);print(json.dumps({k:details[k] for k in ['fine_fitting_profiles','fine_unseen_donor_profiles','counts_by_fine_role']},indent=2),flush=True)

if __name__=='__main__':main()
